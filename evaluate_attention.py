"""Locked 4x evaluation and conditional diagnostics on file-disjoint scans."""
import torch
import random
import numpy as np
import h5py
import csv
from pathlib import Path
from uaf import device
from three_slice_baseline import V5,adjacent
from five_slice_attention import V6,predict6
from train_baseline import prepare_volume
from train_attention import frozen_models
from volume_eval import volume_metrics

@torch.no_grad()
def external6(payload):
    root=Path('/kaggle/input')
    out=Path('/kaggle/working')
    groups,base,ctrl,w,_=frozen_models(root,payload)
    old={p.name for g in groups.values() for p in g}
    paths=sorted(p for p in root.rglob('*.h5') if 'knee-multicoil-val' in p.parts)
    assert len(paths)>=19 and old.isdisjoint({p.name for p in paths})
    random.Random(20261229).shuffle(paths)
    v5=V5().to(device).eval()
    v5.load_state_dict(w)
    v6=V6(w).to(device).eval()
    state=torch.load(next(root.rglob('v6_best.pt')),map_location='cpu',weights_only=True)
    v6.load_state_dict(state['weights'])
    print('Frozen epoch',state['epoch'],flush=True)
    with (out/'external.csv').open('w') as f, (out/'dispersion.csv').open('w') as g:
        writer=csv.writer(f)
        writer.writerow(['volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR'])
        diag=csv.writer(g)
        diag.writerow(['volume','quintile','mean_sd','RMSE','coverage','corr'])
        for i,p in enumerate(paths[:19]):
            with h5py.File(p) as h:
                n=len(h['kspace'])
            slab,_=prepare_volume(p,934000+i,0,n,base,ctrl)
            t=slab[:,5]
            v5pred=torch.cat([v5(adjacent(slab[:,:5],ids).to(device)).cpu()
                              for ids in torch.arange(n).split(4)])
            single=predict6(v6,slab)[0]
            flip,sd=predict6(v6,slab,True)
            for name,x in [('V4_control',slab[:,0]),('V5',v5pred),('V6',single),('V6_flip',flip)]:
                writer.writerow([i,n,name,*volume_metrics(t.numpy(),x.numpy())])
            err=(flip-t).abs()
            corr=float(torch.corrcoef(torch.stack((sd.flatten(),err.flatten())))[0,1])
            for q,idx in enumerate(torch.argsort(sd.flatten()).chunk(5)):
                a,b=sd.flatten()[idx],err.flatten()[idx]
                diag.writerow([i,q+1,float(a.mean()),float(b.square().mean().sqrt()),
                               float((b<=1.96*a).float().mean()),corr])
            if i in (0,6,12):
                j=n//2
                np.savez_compressed(out/f'example{i}.npz',reference=t[j].numpy(),v4=slab[j,0].numpy(),
                    v5=v5pred[j].numpy(),v6=single[j].numpy(),flip=flip[j].numpy(),sd=sd[j].numpy())
            f.flush()
            g.flush()
            print('held-out volume',i,n,flush=True)
