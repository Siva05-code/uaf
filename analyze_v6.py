"""Aggregate V6 and held-out data by volume. No model selection on held-out data."""
from pathlib import Path
import csv
import numpy as np

out=Path('results/v6')
out.mkdir(exist_ok=True,parents=True)
metrics=['PSNR','SSIM','NMSE','slice_PSNR']

def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def score(rows,name):
    r=sorted([x for x in rows if x['method']==name],key=lambda x:int(x['volume']))
    assert [int(x['volume']) for x in r]==list(range(19))
    values=np.array([[float(x[k]) for k in metrics] for x in r])
    assert np.isfinite(values).all()
    return values,[int(x['slices']) for x in r]

def compare(label,rows,methods,pairs):
    scores={}
    totals=[]
    sizes=None
    for m in methods:
        a,n=score(rows,m)
        if sizes is not None:assert sizes==n
        sizes=n
        scores[m]=a
        totals.append(dict(method=m,slices=sum(n),above40=int((a[:,0]>=40).sum()),**dict(zip(metrics,a.mean(0)))))
    write(label+'_summary.csv',totals)
    ix=np.random.default_rng(2026).integers(19,size=(10000,19))
    changes=[]
    for method,ref in pairs:
        diff=scores[method]-scores[ref]
        low,high=np.percentile(diff[ix].mean(1),[2.5,97.5],axis=0)
        for j,k in enumerate(metrics):
            changes.append(dict(method=method,reference=ref,metric=k,change=diff[:,j].mean(),
                                lower=low[j],upper=high[j],positive=int((diff[:,j]>0).sum())))
    write(label+'_paired.csv',changes)
    print(label,[(r['method'],round(r['PSNR'],4)) for r in totals])

def main():
    if (out/'v6_validation.csv').exists():
        r=read(out/'v6_validation.csv')+read('results/v5/validation.csv')
        compare('validation',r,['V4_control','V5','V6','V6_flip'],[('V6','V5'),('V6_flip','V5')])
    if (out/'benchmark.csv').exists():
        b=read(out/'benchmark.csv')
        for rate in ('4','6','8'):
            r=[x for x in b if x['R']==rate]
            names=['V5','center_repeat']
            if sum(x['method']=='VarNet' for x in r)==19:names.append('VarNet')
            compare('benchmark_'+rate,r,names,[('V5',m) for m in names[1:]])
    if (out/'external.csv').exists():
        r=read(out/'external.csv')
        names=['V4_control','V5','V6','V6_flip']
        pairs=[('V6','V5'),('V6_flip','V5')]
        if (out/'benchmark.csv').exists():
            br=[x for x in read(out/'benchmark.csv') if x['R']=='4']
            np.testing.assert_allclose(score(br,'V5')[0],score(r,'V5')[0],atol=.001)
            if sum(x['method']=='VarNet' for x in br)==19:
                r.extend(x for x in br if x['method']=='VarNet')
                names.append('VarNet')
                pairs.append(('V6','VarNet'))
        compare('heldout',r,names,pairs)

if __name__=='__main__':
    main()
