"""Cache independent public representations. Run from an empty training folder on CUDA."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

ROOT = Path('data')
ROOT.mkdir(exist_ok=True)


def save(name, x, labels, test, model):
    assert len(labels) == len(test) == len(x) and np.isfinite(x).all()
    key = hashlib.sha256()
    y, test = np.asarray(labels, dtype='int32'), np.asarray(test, dtype=bool)
    x = x.astype('float16')
    for a in (x,y,test):
        key.update(a.tobytes())
    np.savez(name+'.npz', x=x, y=y, test=test)
    meta = dict(torch=torch.__version__, torchvision=torchvision.__version__,
                device=torch.cuda.get_device_name(), model=model, shape=list(x.shape),
                labels=int(np.unique(y).size), ntest=int(test.sum()), sha256=key.hexdigest())
    Path(name+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(name,meta,flush=True)


def images(name, transform):
    if name == 'flowers':
        return [datasets.Flowers102(ROOT, split=s, transform=transform, download=True)
                for s in ('train','val','test')]
    if name == 'dtd':
        return [datasets.DTD(ROOT, split=s, partition=1, transform=transform, download=True)
                for s in ('train','val','test')]
    assert name == 'cifar'
    train = datasets.CIFAR100(ROOT, train=True, transform=transform, download=True)
    # 120 per source class, including both candidate and reward sets.
    rng = np.random.default_rng(812)
    idx = np.concatenate([rng.permutation(np.flatnonzero(np.asarray(train.targets)==c))[:120]
                          for c in range(100)])
    return [Subset(train,idx),datasets.CIFAR100(ROOT,train=False,transform=transform)]


@torch.inference_mode()
def vision(name, encoder):
    if encoder == 'vit':
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        net = models.vit_b_16(weights=weights, progress=False)
        net.heads = torch.nn.Identity()
    else:
        assert encoder == 'resnet'
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        net = models.resnet50(weights=weights, progress=False)
        net.fc = torch.nn.Identity()
    net.eval().cuda()
    features, labels, test = [], [], []
    splits = images(name,weights.transforms())
    for i, part in enumerate(splits):
        for x,y in DataLoader(part,batch_size=160,shuffle=False,num_workers=4,pin_memory=True):
            features.append(net(x.cuda()).cpu().numpy())
            labels.extend(y.tolist())
            test.extend([i==len(splits)-1]*len(x))
    save(name+'_'+encoder,np.vstack(features),labels,test,str(weights))


@torch.inference_mode()
def text():
    from transformers import BertModel, BertTokenizerFast
    bert = '86b5e0934494bd15c9632b12f734a8a67f723594'
    clinc = '828f8093932c8fe6ca7936c3d2e52903b1c523de'
    directory = ROOT/'bert'
    directory.mkdir(exist_ok=True)
    for name in ('config.json','vocab.txt','tokenizer_config.json','tokenizer.json','model.safetensors'):
        if not (directory/name).exists():
            urllib.request.urlretrieve(f'https://huggingface.co/google-bert/bert-base-uncased/resolve/{bert}/{name}',directory/name)
    url = f'https://raw.githubusercontent.com/clinc/oos-eval/{clinc}/data/data_full.json'
    source = json.loads(urllib.request.urlopen(url).read())
    seen = {t.strip().casefold() for t,_ in source['train']}
    vocab = sorted({c for _,c in source['train']})
    holdout = [(t,c) for t,c in source['test'] if t.strip().casefold() not in seen]
    rows = source['train']+holdout
    tok = BertTokenizerFast.from_pretrained(directory,local_files_only=True)
    net = BertModel.from_pretrained(directory,local_files_only=True).eval().cuda()
    features = []
    for i in range(0,len(rows),128):
        inputs = tok([t for t,_ in rows[i:i+128]],padding='max_length',max_length=32,
                     truncation=True,return_tensors='pt').to('cuda')
        h = net(**inputs).last_hidden_state
        valid = inputs.attention_mask.float().unsqueeze(-1)
        features.append(((h*valid).sum(1)/valid.sum(1)).cpu().numpy())
    save('clinc_bert',np.vstack(features),[vocab.index(c) for _,c in rows],
         np.arange(len(rows))>=len(source['train']),bert)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    for target in sys.argv[1:]:
        if target == 'clinc_bert':
            text()
        else:
            vision(*target.split('_'))
