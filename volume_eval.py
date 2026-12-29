"""Full volumes in original units, using the study's retrospective masks."""
import csv
import io
from pathlib import Path
import numpy as np
import torch
import h5py
from skimage.metrics import structural_similarity
from uaf import sample, device, UAF, split_files, verify, crop


def volume_metrics(target, prediction):
    assert target.shape == prediction.shape and target.ndim == 3
    peak = float(target.max())
    err = (target.astype(np.float64) - prediction)**2
    psnr = 10*np.log10(peak**2 / err.mean())
    nmse = err.sum()/np.square(target.astype(np.float64)).sum()
    ssim = np.mean([structural_similarity(t, p, data_range=peak)
                    for t,p in zip(target,prediction)])
    slice_psnr = np.mean(10*np.log10(target.max((1,2))**2 / err.mean((1,2))))
    assert np.isfinite([psnr,ssim,nmse,slice_psnr]).all()
    return psnr, ssim, nmse, slice_psnr


@torch.no_grad()
def evaluate(payload, root=Path('/kaggle/input'), out=Path('/kaggle/working')):
    verify()
    state = torch.load(io.BytesIO(payload), map_location=device, weights_only=True)
    assert state['epoch']==46
    model=UAF().to(device).eval()
    model.load_state_dict(state['weights'])
    groups=split_files(root)
    assert [len(groups[x]) for x in ('train','val','test')]==[156,19,19]
    with (out/'volume.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['split','R','volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR'])
        for split,rate in [('val',4),('test',4),('test',6),('test',8)]:
            for i,path in enumerate(groups[split]):
                with h5py.File(path) as h:
                    target=h['reconstruction_rss'][:]
                n=len(target)
                pred={key:np.empty_like(target) for key in ['V2','adjoint']}
                for j in range(n):
                    d,scale,_=sample(path,480000+1000*rate+i,rate,offset=j-n//2,details=True)
                    x,_,_=model(d)
                    for key,z in [('V2',x),('adjoint',d[3])]:
                        pred[key][j]=(crop(z.abs(),d[4])*scale).cpu().numpy()
                for key,y in pred.items():
                    writer.writerow([split,rate,i,n,key,*volume_metrics(target,y)])
                f.flush()
                print(split,rate,i,n,flush=True)
