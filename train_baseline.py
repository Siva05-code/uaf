"""Kaggle 4x V5 experiment. Only weights and coded metrics leave the process."""
import csv
import hashlib
import io
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import h5py
from uaf import UAF, sample, split_files, verify, device
from sensitivity_refiner import Refiner
from three_slice_baseline import V5, features, adjacent, v5_loss
from volume_eval import volume_metrics


def write_state(obj,path):
    temp=path.with_suffix('.part')
    torch.save(obj,temp)
    temp.replace(path)


@torch.no_grad()
def prepare_volume(path,seed,start,count,base,control):
    with h5py.File(path) as h:
        n=len(h['kspace'])
    data=[]
    scales=[]
    for j in range(start,start+count):
        d,scale,s=sample(path,seed,4,offset=j-n//2,details=True)
        inputs=features(d,s,base,control)
        batch=torch.cat((inputs,d[4][None]),0)
        assert torch.isfinite(batch).all()
        data.append(batch.cpu())
        scales.append(scale)
    # One input-derived scale per volume preserves through-plane intensity.
    scales=torch.stack(scales).cpu()
    peak=scales.max()
    slab=torch.stack(data)*(scales/peak)[:,None,None,None]
    return slab,peak


@torch.no_grad()
def assess(model,volumes,final=False):
    model.eval()
    rows=[]
    for i,(slab,scale) in enumerate(volumes):
        pred=[]
        for ids in torch.arange(len(slab)).split(4):
            x=adjacent(slab[:,:5],ids).to(device)
            pred.append(model(x).cpu())
        t=slab[:,5]*scale
        for name,x in [('V4_control',slab[:,0]*scale),('V5',torch.cat(pred)*scale)]:
            if final:
                vals=volume_metrics(t.numpy(),x.numpy())
            else:
                vals=[float(10*torch.log10(t.max().square()/(x-t).square().mean()))]
            assert np.isfinite(vals).all()
            rows.append([i,len(slab),name,*vals])
    return rows


def train_v5(payload,root=Path('/kaggle/input'),out=Path('/kaggle/working'),epochs=32,
             limit_hours=8.5):
    start_time=time.monotonic()
    print('GPU',torch.cuda.get_device_name(),flush=True)
    verify()
    groups=split_files(root)
    assert [len(groups[k]) for k in ('train','val','test')]==[156,19,19]
    digest=hashlib.sha256(json.dumps({k:[p.name for p in v] for k,v in groups.items()},sort_keys=True).encode()).hexdigest()
    base=UAF().to(device).eval()
    base.load_state_dict(torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)['weights'])
    state=torch.load(next(root.rglob('pilot_resume.pt')),map_location='cpu',weights_only=True)
    assert state['digest']==digest and state['epoch']==12
    control=Refiner(False).to(device).eval()
    control.load_state_dict(state['weights']['control'])
    del state
    torch.manual_seed(2026)
    model=V5().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=8e-6)
    scaler=torch.amp.GradScaler('cuda')
    progress=out/'v5_resume.pt'
    run=dict(epoch=0,step=0,best=-1.,stale=0,history=[],digest=digest,epochs=epochs)
    previous=progress if progress.exists() else next(root.rglob('v5_resume.pt'),None)
    if previous:
        run=torch.load(previous,map_location='cpu',weights_only=True)
        assert run['digest']==digest and run['epochs']==epochs
        model.load_state_dict(run['model'])
        opt.load_state_dict(run['opt'])
        scheduler.load_state_dict(run['scheduler'])
        scaler.load_state_dict(run['scaler'])
    def save():
        run.update(model=model.state_dict(),opt=opt.state_dict(),scheduler=scheduler.state_dict(),
                   scaler=scaler.state_dict())
        write_state(run,progress)
    val=[]
    train=[]
    for split,paths in [('val',groups['val']),('train',groups['train'])]:
        for i,p in enumerate(paths):
            with h5py.File(p) as h:
                n=len(h['kspace'])
            if split=='val':
                val.append(prepare_volume(p,484000+i,0,n,base,control))
            else:
                count=min(18,n)
                start=random.Random(8700+i).randint(0,n-count)
                slab,_=prepare_volume(p,850000+i,start,count,base,control)
                train.append(slab.half())
            if (i+1)%5==0:
                print('cache',split,i+1,round(time.monotonic()-start_time),flush=True)
        if split=='val':
            assert sum(len(s) for s,_ in val)==656
            v4=np.mean([r[3] for r in assess(model,val) if r[2]=='V4_control'])
            assert abs(v4-37.05119)<.005, v4
            print('V4 check',v4,flush=True)
    del base,control
    torch.cuda.empty_cache()
    save()
    while run['epoch']<epochs and run['stale']<6:
        e=run['epoch']+1
        model.train()
        tasks=[(i,j) for i,vol in enumerate(train) for j in range(1,len(vol)-1)]
        random.Random(94000+e).shuffle(tasks)
        for pos in range(run['step'],len(tasks),4):
            batch=tasks[pos:pos+4]
            x=torch.stack([train[i][j-1:j+2,:5].flatten(0,1) for i,j in batch]).to(device).float()
            t=torch.stack([train[i][j,5] for i,j in batch]).to(device).float()
            rng=random.Random(e*100000+pos)
            dims=[ax for ax in (-1,-2) if rng.random()<.5]
            if dims:
                x,t=x.flip(dims),t.flip(dims)
            if rng.random()<.5:
                x=x.view(len(x),3,5,*x.shape[-2:]).flip(1).flatten(1,2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(x)
            loss=v5_loss(pred.float(),t)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            run['step']=pos+len(batch)
            if run['step']%800==0:
                save()
                print('epoch',e,'slices',run['step'],flush=True)
        rows=assess(model,val)
        psnr=float(np.mean([r[3] for r in rows if r[2]=='V5']))
        print('epoch PSNR',e,psnr,flush=True)
        run['history'].append([e,psnr])
        if psnr>run['best']:
            run.update(best=psnr,best_epoch=e,stale=0,best_weights={
                k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        else:
            run['stale']+=1
        scheduler.step()
        run.update(epoch=e,step=0)
        save()
        if time.monotonic()-start_time>=limit_hours*3600:
            break
    model.load_state_dict(run['best_weights'])
    write_state(dict(weights=run['best_weights'],epoch=run['best_epoch'],psnr=run['best']),out/'v5_best.pt')
    rows=assess(model,val,True)
    with (out/'v5_validation.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR'])
        writer.writerows(rows)
    with (out/'v5_history.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','PSNR'])
        writer.writerows(run['history'])
    print('finished',run['best_epoch'],run['best'],flush=True)
