"""Matched 4x pilot with automatic continuation and paired validation."""
import random
import time
import json
import io
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from uaf import device, sample, UAF, split_files, metrics, verify
from sensitivity_refiner import Refiner, objective


def atomic(obj,path):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def run_pilot(payload,root=Path('/kaggle/input'),out=Path('/kaggle/working')):
    assert device=='cuda'
    print(torch.cuda.get_device_name(),flush=True)
    verify()
    groups=split_files(root)
    assert [len(groups[x]) for x in ('train','val','test')]==[156,19,19]
    digest=hashlib.sha256(json.dumps({k:[p.name for p in v] for k,v in groups.items()},sort_keys=True).encode()).hexdigest()
    base=UAF().to(device).eval().requires_grad_(False)
    ck=torch.load(io.BytesIO(payload),map_location=device,weights_only=True)
    assert ck['epoch']==46
    base.load_state_dict(ck['weights'])
    models={}
    opts={}
    for name in ['guided','control']:
        torch.manual_seed(42)
        models[name]=Refiner(name=='guided').to(device)
        opts[name]=torch.optim.AdamW(models[name].parameters(),lr=5e-5,weight_decay=1e-4)
    path=out/'pilot_resume.pt'
    state=dict(epoch=0,index=0,history=[],digest=digest,limit=3,best=-1e9,stale=0)
    source=path if path.exists() else next(root.rglob('pilot_resume.pt'),None)
    if source:
        state=torch.load(source,map_location='cpu',weights_only=True)
        assert state['digest']==digest
        for key in models:
            models[key].load_state_dict(state['weights'][key])
            opts[key].load_state_dict(state['opt'][key])
    def save():
        state.update(weights={k:m.state_dict() for k,m in models.items()},
                     opt={k:o.state_dict() for k,o in opts.items()})
        atomic(state,path)
    save()
    while state['epoch']<state['limit']:
        e=state['epoch']+1
        order=list(enumerate(groups['train']))
        random.Random(2026+e).shuffle(order)
        for model in models.values():
            model.train()
        for j in range(state['index'],len(order)):
            i,p=order[j]
            d,_,s=sample(p,3000000+e*1000+i,4,offset=((i+5*e)%16)-8,details=True)
            with torch.no_grad():
                init=base(d)[0]
            for name,net in models.items():
                opt=opts[name]
                opt.zero_grad(set_to_none=True)
                x,v=net(d,s,init)
                loss=objective(x,v,d,net.guided)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                del x,v,loss
            state['index']=j+1
            if (j+1)%12==0:
                save()
                print('epoch',e,'updates per arm',j+1,flush=True)
        for model in models.values():
            model.eval()
        rows=[]
        with torch.no_grad():
            for i,p in enumerate(groups['val']):
                for offset in (-3,0,3):
                    d,_,s=sample(p,484000+i,4,offset=offset,details=True)
                    init=base(d)[0]
                    for name in ['V2','guided','control']:
                        x=init if name=='V2' else models[name](d,s,init)[0]
                        row=[e,i,offset,name,*metrics(x,d)]
                        assert np.isfinite(row[4:]).all()
                        rows.append(row)
        means={k:np.mean([r[4:] for r in rows if r[3]==k],axis=0).tolist() for k in ('V2','guided','control')}
        print('validation',e,means,flush=True)
        a,b=means['guided'],means['V2']
        if a[0]>state['best']:
            state.update(best=a[0],stale=0)
            atomic(dict(epoch=e,weights=models['guided'].state_dict(),means=means),out/'guided_best.pt')
        else:
            state['stale']+=1
        state['history']+=rows
        state.update(epoch=e,index=0)
        if e==3 and a[0]>=b[0]+.10 and a[1]>=b[1]-.002 and a[3]<=1.05*b[3]:
            state['limit']=12
        if e>3 and state['stale']>=3:
            state['limit']=e
        save()
        with (out/'pilot.csv').open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['epoch','volume','offset','method','PSNR','SSIM','NMSE','Ek'])
            writer.writerows(state['history'])
        (out/'progress.json').write_text(json.dumps(dict(epoch=e,limit=state['limit'],means=means)))
