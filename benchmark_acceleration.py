"""Fixed held-out multicoil knee evaluation. Never select weights on this set."""
from pathlib import Path
import torch,sys,subprocess,hashlib,io,csv,random,time,json
import numpy as np
import h5py
from uaf import device,sample,crop,UAF
from sensitivity_refiner import Refiner
from three_slice_baseline import features,adjacent,V5
from volume_eval import volume_metrics


def varnet_pretrained():
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','fastmri==0.3.0'],check=True,timeout=200)
    from fastmri.models import VarNet
    net=VarNet(num_cascades=12,pools=4,chans=18,sens_pools=4,sens_chans=8)
    url='https://dl.fbaipublicfiles.com/fastMRI/trained_models/varnet/knee_leaderboard_state_dict.pt'
    file='/tmp/varnet-knee.pt'
    torch.hub.download_url_to_file(url,file,progress=False)
    net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return net.to(device).eval()


def timed(fn):
    torch.cuda.synchronize()
    start=time.perf_counter()
    result=fn()
    torch.cuda.synchronize()
    return result,(time.perf_counter()-start)*1000


@torch.no_grad()
def benchmark(payload):
    root=Path('/kaggle/input')
    out=Path('/kaggle/working')
    paths=sorted(p for p in root.rglob('*.h5') if 'knee-multicoil-val' in p.parts)
    assert len(paths)>=19
    assert not any(hashlib.sha256(p.name.encode()).hexdigest() in training_names for p in paths)
    random.Random(20261229).shuffle(paths)
    chosen=paths[:19]
    print('held-out',len(chosen),torch.cuda.get_device_name(),flush=True)
    def load(p):
        return torch.load(p,map_location='cpu',weights_only=True)
    base=UAF().to(device).eval()
    base.load_state_dict(load(io.BytesIO(payload))['weights'])
    ctrl=Refiner(False).to(device).eval()
    ctrl.load_state_dict(load(next(root.rglob('pilot_resume.pt')))['weights']['control'])
    model=V5().to(device).eval()
    model.load_state_dict(load(next(root.rglob('v5_best.pt')))['weights'])
    try:
        varnet=varnet_pretrained()
    except Exception as exc:
        print('VarNet unavailable',repr(exc)[:400],flush=True)
        varnet=None
    costs={k:sum(p.numel() for p in net.parameters()) for k,net in [('base',base),('control',ctrl),('V5_head',model)]}
    if varnet is not None:
        costs['VarNet']=sum(p.numel() for p in varnet.parameters())
    (out/'parameters.json').write_text(json.dumps(costs))
    with (out/'benchmark.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['R','volume','slices','method','PSNR','SSIM','NMSE','slice_PSNR','ms_slice','peak_MB'])
        for rate in [4,6,8]:
            for i,p in enumerate(chosen):
                with h5py.File(p) as h:
                    assert h['kspace'].ndim==4 and 'mask' not in h
                    target=h['reconstruction_rss'][:]
                n=len(target)
                feats=[]
                scales=[]
                var=[]
                front=vt=peak=vpeak=flops=0
                seed=930000+rate*1000+i
                for j in range(n):
                    d,scale,s=sample(p,seed,rate,offset=j-n//2,details=True)
                    torch.cuda.reset_peak_memory_stats()
                    initial=torch.cuda.memory_allocated()
                    x,elapsed=timed(lambda:features(d,s,base,ctrl))
                    front+=elapsed
                    peak=max(peak,torch.cuda.max_memory_allocated()-initial)
                    feats.append(x.cpu())
                    scales.append(scale)
                    if varnet is not None:
                        try:
                            k=torch.view_as_real(d[2]*scale)[None]
                            m=d[5].view(1,1,1,-1,1)
                            torch.cuda.reset_peak_memory_stats()
                            initial=torch.cuda.memory_allocated()
                            y,elapsed=timed(lambda:varnet(k,m)[0])
                            vt+=elapsed
                            vpeak=max(vpeak,torch.cuda.max_memory_allocated()-initial)
                            var.append(crop(y,d[4]).cpu())
                        except Exception as exc:
                            print('VarNet inference unavailable',repr(exc)[:400],flush=True)
                            varnet=None
                            torch.cuda.empty_cache()
                maximum=torch.stack(scales).max().cpu()
                slab=torch.stack(feats)*(torch.stack(scales).cpu()/maximum)[:,None,None,None]
                for name in ['V5','center_repeat','VarNet']:
                    if name=='VarNet':
                        if len(var)!=n:continue
                        pred=torch.stack(var)
                        ms,mem=vt/n,vpeak
                    else:
                        preds=[]
                        extra=0
                        mem=peak
                        for ids in torch.arange(n).split(4):
                            a=adjacent(slab,ids).to(device)
                            if name=='center_repeat':
                                a=a[:,5:10].repeat(1,3,1,1)
                            torch.cuda.reset_peak_memory_stats()
                            initial=torch.cuda.memory_allocated()
                            z,elapsed=timed(lambda:model(a))
                            extra+=elapsed
                            mem=max(mem,torch.cuda.max_memory_allocated()-initial)
                            preds.append(z.cpu())
                        pred=torch.cat(preds)*maximum
                        ms=(front+extra)/n
                    w.writerow([rate,i,n,name,*volume_metrics(target,pred.numpy()),ms,mem/2**20])
                    f.flush()
                print('done',rate,i,n,flush=True)
