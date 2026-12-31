"""Verify the final V5 checkpoint, paired measurements and manuscript update."""
from pathlib import Path
import csv
import shutil
import numpy as np
import torch
from three_slice_baseline import V5

source=Path('.private/bharani5') if Path('.private/bharani5/v5_best.pt').exists() else Path('.private/v5-output')
dest=Path('results/v5')
weights=Path('outputs/v5')
fields=['PSNR','SSIM','NMSE','slice_PSNR']

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (dest/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    ck=torch.load(source/'v5_best.pt',map_location='cpu',weights_only=True)
    model=V5()
    model.load_state_dict(ck['weights'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    history=read(source/'v5_history.csv')
    assert [int(r['epoch']) for r in history]==list(range(1,len(history)+1))
    assert 1<=len(history)<=32
    best=max(history,key=lambda r:float(r['PSNR']))
    assert ck['epoch']==int(best['epoch']) and abs(ck['psnr']-float(best['PSNR']))<1e-5
    old=read(Path('results/v4/validation.csv'))
    rows=read(source/'v5_validation.csv')
    assert len(rows)==38
    def array(data,method):
        group=sorted([r for r in data if r['method']==method],key=lambda r:int(r['volume']))
        assert [int(r['volume']) for r in group]==list(range(19))
        assert [int(r['slices']) for r in group]==[int(r['slices']) for r in old if r['method']=='V2']
        a=np.array([[float(r[k]) for k in fields] for r in group])
        assert np.isfinite(a).all()
        return a
    a=array(rows,'V5')
    b=array(rows,'V4_control')
    assert np.allclose(b,array(old,'control'),atol=.001)
    assert abs(a[:,0].mean()-ck['psnr'])<.001
    scores={'V2':array(old,'V2'),'V4 guided':array(old,'guided'),'V4 control':b,'V5':a}
    dest.mkdir(parents=True,exist_ok=True)
    weights.mkdir(parents=True,exist_ok=True)
    for name in ('v5_best.pt','v5_resume.pt'):
        shutil.copy2(source/name,weights/name)
    write('validation.csv',rows)
    write('history.csv',history)
    write('summary.csv',[dict(method=k,**dict(zip(fields,x.mean(0)))) for k,x in scores.items()])
    ix=np.random.default_rng(42).integers(19,size=(10000,19))
    changes=[]
    for name,x in list(scores.items())[:-1]:
        d=a-x
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0)
        for k,m in enumerate(fields):
            changes.append(dict(comparator=name,metric=m,change=d[:,k].mean(),lower=lo[k],
                                upper=hi[k],increased=int((d[:,k]>0).sum())))
    write('paired.csv',changes)
    diff=next(r for r in changes if r['comparator']=='V4 control' and r['metric']=='PSNR')
    text=f"""## V5 adjacent-slice refinement at 4×

We froze the V2 and V4 control networks. A 2,861,401-parameter residual U-Net processed the central slice and two neighbors. Each slice contributed V4 and V2 magnitude, undersampled coil root-sum-of-squares magnitude, adjoint magnitude and backprojected residual magnitude. Pooled feature differences provided three spatial scales with learned channel weights. We used the existing coil maps and learned V4 corrections. V5 predicts a magnitude correction without a subsequent complex data-consistency step.

Training sampled a contiguous slab of up to 18 slices in each of 156 volumes, using interior slices as targets. The loss combined absolute error, normalized squared error, local structural dissimilarity and Fourier-domain error. We selected epoch {ck['epoch']} from {len(history)} epochs by mean volume PSNR on the same 19 validation volumes used below. At volume boundaries we repeated the nearest available slice.

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
"""
    for name,x in scores.items():
        p,s,n,_=x.mean(0)
        text+=f'| {name} | {p:.3f} | {s:.4f} | {n:.5f} |\n'
    text+=f"""
The mean V5 minus V4 control PSNR difference was {diff['change']:+.3f} dB (paired bootstrap 95% interval {diff['lower']:+.3f} to {diff['upper']:+.3f}). V5 improved PSNR in {diff['increased']} of 19 volumes. {int((a[:,0]>=40).sum())} volumes reached 40 dB. These intervals omit checkpoint-selection uncertainty. The results describe validation performance on this subset and cannot establish performance on the PromptMR benchmark.
"""
    (dest/'report.md').write_text(text)
    p=Path('experiment-history.md')
    s=p.read_text()
    left=s.split('## Discussion and limitations')[0].split('## V5 adjacent-slice')[0]
    left=left.split('## V5 adjacent-slice')[0]
    p.write_text(left+text+'\n## Discussion and limitations'+s.split('## Discussion and limitations',1)[1])
    print(text)

if __name__=='__main__':
    main()
