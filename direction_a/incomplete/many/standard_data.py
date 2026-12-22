"""DINOv2 on the test-only portions of three established few-shot datasets."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from vision_data import SOURCES,Images,fetch,partition

BENCHMARKS={
    'cifarfs':('GATE-engine/cifarfs','a804c12cc85675b0a21d85a664c578f902b915ef',{
        'data/test-00000-of-00001-6e06f87d92fce065.parquet':'59211e2ff7dd943fe1bf929b84090c38061e6d827ee75ca665a78f82df143423'}),
    'fc100':('GATE-engine/fc100','b3c3df08f89a1a0c5e6ed230fb500ad477bc5326',{
        'data/test-00000-of-00001-425c0f08f8f96a44.parquet':'cdbb9fe34fb90ab2af7ead92643d0f1d708861d5fcb64c5ef6b7bbaad7d2dcfa'}),
    'mini':('GATE-engine/mini_imagenet','f4fd85af7140e29002fdf9c121e38cc0bb7b3a1a',{
        'data/test-00000-of-00002-a07875a8dd83cc9a.parquet':'cd4c7b94f8dd482005bd3f3e4d8d67283f221aa5b01b189d6f849d1cb950a134',
        'data/test-00001-of-00002-5ef02806b1ca244c.parquet':'632a577d24873feb2759588658d1beb5dd332c615109c68681dd58c713df99fe'})}


def run():
    from embed import save
    import torch
    from transformers import Dinov2Model
    from torchvision import transforms
    SOURCES.update(BENCHMARKS)
    net=Dinov2Model.from_pretrained('data/dino',local_files_only=True).cuda().eval()
    prep=transforms.Compose([transforms.Resize(256,interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with ThreadPoolExecutor(4) as executor,torch.inference_mode():
        files={d:[executor.submit(fetch,d,path) for path in BENCHMARKS[d][2]] for d in BENCHMARKS}
        for d in BENCHMARKS:
            feature,labels=[],[]
            for job in files[d]:
                shard=Images(job.result(),d,prep)
                labels.extend(shard.labels)
                for x in torch.utils.data.DataLoader(shard,batch_size=128,num_workers=3):
                    feature.append(net(x.cuda()).last_hidden_state[:,0].cpu().numpy())
            x=np.vstack(feature).astype('float16')
            ids,y,t=partition(d,x,np.asarray(labels),None)
            assert len(np.unique(y))==20 and min(np.bincount(y))>100
            save(d,x[ids],y,t,'facebook/dinov2-base f9e44c814b77203eaa57a6bdbbd535f21ede1415')


if __name__=='__main__':
    run()
