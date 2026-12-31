"""Evaluate matched final checkpoints at 4x on validation volumes only."""
import csv
from pathlib import Path
import torch
import numpy as np
import h5py
from uaf import device, UAF, crop, sample, split_files
from sensitivity_refiner import Refiner
from volume_eval import volume_metrics


@torch.no_grad()
def full_validation(payload,root=Path('/kaggle/input'),out=Path('/kaggle/working')):
    import io
    import hashlib
    import json
    groups=split_files(root)
    digest=hashlib.sha256(json.dumps({k:[p.name for p in v] for k,v in groups.items()},sort_keys=True).encode()).hexdigest()
    states=list(root.rglob('pilot_resume.pt'))
    assert len(states)==1,states
    state=torch.load(states[0],map_location='cpu',weights_only=True)
    assert state['digest']==digest and state['epoch']==state['limit']
    base=UAF().to(device).eval()
    base.load_state_dict(torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)['weights'])
    models={k:Refiner(k=='guided').to(device).eval() for k in ['guided','control']}
    for k,model in models.items():
        model.load_state_dict(state['weights'][k])
    with (out/'validation.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['epoch','volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR'])
        for i,p in enumerate(groups['val']):
            with h5py.File(p) as h:
                t=h['reconstruction_rss'][:]
            n=len(t)
            arrays={k:np.empty_like(t) for k in ['V2','guided','control']}
            for j in range(n):
                d,scale,s=sample(p,484000+i,4,offset=j-n//2,details=True)
                x=base(d)[0]
                for k in arrays:
                    pred=x if k=='V2' else models[k](d,s,x)[0]
                    arrays[k][j]=(crop(pred.abs(),d[4])*scale).cpu().numpy()
            for k,a in arrays.items():
                w.writerow([state['epoch'],i,n,k,*volume_metrics(t,a)])
            f.flush()
            print('validated',i,n,flush=True)
