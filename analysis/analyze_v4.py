"""Check Kaggle records and generate aggregate study tables."""
import csv
from pathlib import Path
import numpy as np

output=Path('results/v4')
output.mkdir(parents=True,exist_ok=True)

def records(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def save(file, rows):
    with (output/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def volumes(p):
    rows=records(p)
    rates=[('val',4),('test',4),('test',6),('test',8)]
    keys={(r['split'],int(r['R']),int(r['volume']),r['method']) for r in rows}
    assert len(rows)==len(keys)==152
    assert keys=={(s,a,i,m) for s,a in rates for i in range(19) for m in ['V2','adjoint']}
    result=[]
    for split,rate in rates:
        for name in ('adjoint','V2'):
            g=[r for r in rows if (r['split'],r['R'],r['method'])==(split,str(rate),name)]
            n=np.array([int(r['slices']) for r in g])
            assert (n>0).all()
            vals=np.array([[float(r[k]) for k in ('PSNR','SSIM','NMSE','slice_PSNR')] for r in g])
            assert np.isfinite(vals).all()
            psnr,ssim,nmse,sp=vals.mean(0)
            result.append(dict(split=split,R=rate,method=name,volumes=len(g),slices=n.sum(),PSNR=psnr,
                               SSIM=ssim,NMSE=nmse,mean_slice_PSNR=sp,aggregation_change=psnr-sp))
    save('volumes.csv',rows)
    save('volume_summary.csv',result)

def pilot(p):
    rows=records(p)
    e=max(int(r['epoch']) for r in rows)
    assert 3<=e<=12
    methods=['V2','guided','control']
    keys={(int(r['epoch']),int(r['volume']),int(r['offset']),r['method']) for r in rows}
    assert len(rows)==len(keys)==e*171
    assert keys=={(j,i,o,m) for j in range(1,e+1) for i in range(19) for o in [-3,0,3] for m in methods}
    summary=[]
    differences=[]
    rng=np.random.default_rng(42)
    ix=rng.integers(19,size=(10000,19))
    metrics=['PSNR','SSIM','NMSE','Ek']
    for j in range(1,e+1):
        scores={}
        for name in methods:
            batch=[r for r in rows if int(r['epoch'])==j and r['method']==name]
            vals=np.array([[float(r[k]) for k in metrics] for r in sorted(batch,key=lambda r:int(r['volume']))])
            assert np.isfinite(vals).all()
            scores[name]=vals.reshape(19,3,4).mean(1)
            summary.append(dict(epoch=j,method=name,**dict(zip(metrics,vals.mean(0)))))
        for comparator in ['V2','control']:
            diff=scores['guided']-scores[comparator]
            low,high=np.percentile(diff[ix].mean(1),[2.5,97.5],axis=0)
            for k,metric in enumerate(metrics):
                differences.append(dict(epoch=j,comparator=comparator,metric=metric,change=diff[:,k].mean(),
                                        lower=low[k],upper=high[k],increased=(diff[:,k]>0).sum()))
    save('pilot.csv',rows)
    save('pilot_summary.csv',summary)
    save('pilot_paired.csv',differences)

if __name__=='__main__':
    for folder,name,fn in [('volumes','volume',volumes),('pilot','pilot',pilot)]:
        path=Path('.private',folder+'-output',name+'.csv')
        if path.exists():
            fn(path)
            print('Verified',path)


def validation(p):
    rows=records(p)
    methods=['V2','guided','control']
    assert len(rows)==57 and {(int(r['volume']),r['method']) for r in rows}=={(i,m) for i in range(19) for m in methods}
    assert len(set(r['epoch'] for r in rows))==1
    fields=['PSNR','SSIM','NMSE','slice_PSNR']
    vals={}
    summary=[]
    ref=records(output/'volumes.csv')
    for m in methods:
        g=sorted([r for r in rows if r['method']==m],key=lambda r:int(r['volume']))
        assert sum(int(r['slices']) for r in g)==656
        a=vals[m]=np.array([[float(r[k]) for k in fields] for r in g])
        assert np.isfinite(a).all()
        summary.append(dict(epoch=rows[0]['epoch'],method=m,**dict(zip(fields,a.mean(0)))))
    old=[r for r in ref if r['split']=='val' and r['method']=='V2']
    assert np.allclose(vals['V2'],[[float(r[k]) for k in fields] for r in old],atol=.001)
    ix=np.random.default_rng(42).integers(19,size=(10000,19))
    changes=[]
    for m in ('V2','control'):
        d=vals['guided']-vals[m]
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0)
        for j,key in enumerate(fields):
            changes.append(dict(comparator=m,metric=key,change=d[:,j].mean(),lower=lo[j],upper=hi[j],increased=(d[:,j]>0).sum()))
    save('validation.csv',rows)
    save('validation_summary.csv',summary)
    save('validation_paired.csv',changes)
    lines=['# V4 full-volume validation at 4×','','Final epoch %s on 656 slices across 19 reused validation volumes. The two refiners start from the same frozen V2 output.'%rows[0]['epoch'],'','|Model|PSNR (dB)|SSIM|NMSE|','|---|---:|---:|---:|']
    for r in summary:
        lines.append('|{method}|{PSNR:.3f}|{SSIM:.4f}|{NMSE:.5f}|'.format(**r))
    for r in changes:
        if r['metric']=='PSNR':
            lines.append('\nGuided minus {comparator} was {change:+.3f} dB (paired bootstrap 95% interval {lower:+.3f} to {upper:+.3f}).'.format(**r))
    lines.append('\nThese results are exploratory. The pilot used three slices from these same volumes for continuation decisions. The baseline also inherits the original V2 guidance.')
    (output/'validation.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    path=Path('.private/validate-output/validation.csv')
    if path.exists():
        validation(path)
