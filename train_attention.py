"""Train V6 on train volumes only. All selection uses validation volume PSNR."""
import hashlib,json,random,time,csv,io
from pathlib import Path
import numpy as np
import h5py
import torch
from uaf import device,UAF,split_files,verify
from sensitivity_refiner import Refiner
from three_slice_baseline import V5,v5_loss
from five_slice_attention import V6,five,predict6
from train_baseline import prepare_volume,write_state
from volume_eval import volume_metrics


def frozen_models(root,payload):
    groups=split_files(root)
    digest=hashlib.sha256(json.dumps({k:[p.name for p in v] for k,v in groups.items()},sort_keys=True).encode()).hexdigest()
    def read(p):
        return torch.load(p,weights_only=True,map_location='cpu')
    base=UAF().to(device).eval()
    base.load_state_dict(read(io.BytesIO(payload))['weights'])
    state=read(next(root.rglob('pilot_resume.pt')))
    assert state['digest']==digest and state['epoch']==12
    control=Refiner(False).to(device).eval()
    control.load_state_dict(state['weights']['control'])
    ck=read(next(root.rglob('v5_best.pt')))
    assert ck['epoch']==32 and abs(ck['psnr']-38.305285)<.001
    return groups,base,control,ck['weights'],digest


def run6(payload,deadline,epochs=18):
    root,out=Path('/kaggle/input'),Path('/kaggle/working')
    print(torch.cuda.get_device_name(),flush=True)
    verify()
    groups,base,control,weights,digest=frozen_models(root,payload)
    torch.manual_seed(20261229)
    model=V6(weights).to(device)
    opt=torch.optim.AdamW([dict(params=model.core.parameters(),lr=3e-5),
                           dict(params=list(model.fuse.parameters())+list(model.attn.parameters()),lr=1e-4)],
                          weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=2e-6)
    scaler=torch.amp.GradScaler('cuda')
    path=out/'v6_resume.pt'
    run=dict(epoch=0,step=0,best=-1.,stale=0,history=[],digest=digest)
    def save():
        run.update(model=model.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict())
        write_state(run,path)
    source=path if path.exists() else next(root.rglob('v6_resume.pt'),None)
    if source:
        run=torch.load(source,map_location='cpu',weights_only=True)
        assert run['digest']==digest
        model.load_state_dict(run['model'])
        opt.load_state_dict(run['opt'])
        sched.load_state_dict(run['scheduler'])
        scaler.load_state_dict(run['scaler'])
    train=[]
    val=[]
    def score():
        scores=[]
        for slab in val:
            t=slab[:,5]
            pred=predict6(model,slab)[0]
            scores.append(float(10*torch.log10(t.max().square()/(pred-t).square().mean())))
        return float(np.mean(scores))
    for split in ['val','train']:
        for i,p in enumerate(groups[split]):
            with h5py.File(p) as f:
                n=len(f['kspace'])
            if split=='val':
                val.append(prepare_volume(p,484000+i,0,n,base,control)[0])
            else:
                count=min(16,n)
                # A fresh slab and a different mask from the V5 training pass.
                start=random.Random(40800+i).randint(0,n-count)
                slab,_=prepare_volume(p,980000+i,start,count,base,control)
                train.append(slab.half())
            if (i+1)%5==0:
                print('cached',split,i+1,flush=True)
        if split=='val' and not source:
            initial=score()
            assert abs(initial-38.305285)<.005,initial
            print('reproduced V5',initial,flush=True)
            run.update(best=initial,best_epoch=0,best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            save()
    del base,control
    torch.cuda.empty_cache()
    while run['epoch']<epochs and run['stale']<5 and time.monotonic()<deadline:
        e=run['epoch']+1
        model.train()
        tasks=[(i,j) for i,v in enumerate(train) for j in range(2,len(v)-2)]
        random.Random(65200+e).shuffle(tasks)
        for pos in range(run['step'],len(tasks),4):
            batch=tasks[pos:pos+4]
            a=torch.stack([train[i][j-2:j+3,:5].flatten(0,1) for i,j in batch]).to(device).float()
            t=torch.stack([train[i][j,5] for i,j in batch]).to(device).float()
            rng=random.Random(e*100000+pos)
            dims=[ax for ax in (-1,-2) if rng.random()<.5]
            if dims:
                a,t=a.flip(dims),t.flip(dims)
            if rng.random()<.5:
                a=a.reshape(len(a),5,5,*a.shape[-2:]).flip(1).flatten(1,2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                x=model(a)
            err=x-t
            loss=v5_loss(x.float(),t)+.5*(err.square().mean((-2,-1))/t.square().mean((-2,-1)).clamp_min(1e-7)).mean()
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(opt)
            scaler.update()
            run['step']=pos+len(batch)
            if run['step']%624==0:
                save()
                print('epoch',e,'slices',run['step'],flush=True)
        v=score()
        assert np.isfinite(v)
        print('validation PSNR',e,v,flush=True)
        run['history'].append([e,v])
        if v>run['best']:
            run.update(best=v,best_epoch=e,stale=0,best_weights={k:x.detach().cpu().clone() for k,x in model.state_dict().items()})
        else:
            run['stale']+=1
        run.update(epoch=e,step=0)
        sched.step()
        save()
        with (out/'v6_history.csv').open('w') as f:
            csv.writer(f).writerows([['epoch','PSNR']]+run['history'])
    model.load_state_dict(run['best_weights'])
    write_state(dict(epoch=run['best_epoch'],weights=run['best_weights'],score=run['best']),out/'v6_best.pt')
    with (out/'v6_validation.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR','flip_sd_error_corr','coverage_95'])
        for i,slab in enumerate(val):
            t=slab[:,5]
            for aug in [False,True]:
                x,sd=predict6(model,slab,aug)
                err=(t-x).abs()
                corr=float(torch.corrcoef(torch.stack((sd.flatten(),err.flatten())))[0,1]) if aug else ''
                cov=float((err<=1.96*sd).float().mean()) if aug else ''
                w.writerow([i,len(t),'V6_flip' if aug else 'V6',*volume_metrics(t.numpy(),x.numpy()),corr,cov])
                f.flush()
    print('finished',run['best_epoch'],run['best'],flush=True)
