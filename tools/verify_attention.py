"""Check saved V6 weights, history and the slice/volume accounting."""
from pathlib import Path
import csv,shutil
import torch
from five_slice_attention import V6
from analysis.analyze_attention import read,score,main

def verify_saved(p):
    def load(q):
        return torch.load(q,weights_only=True,map_location='cpu')
    a=load(p/'v6_best.pt')
    s=load(p/'v6_resume.pt')
    h=read(p/'v6_history.csv')
    net=V6(load(Path('outputs/v5/v5_best.pt'))['weights'])
    net.load_state_dict(a['weights'])
    assert all(torch.isfinite(t).all() and torch.equal(t,s['best_weights'][k]) for k,t in net.state_dict().items())
    assert [[int(r['epoch']),float(r['PSNR'])] for r in h]==s['history']
    assert s['epoch']==len(h) and a['epoch']==s['best_epoch']==max(range(1,len(h)+1),key=lambda j:float(h[j-1]['PSNR']))
    rows=read(p/'v6_validation.csv')
    assert len(rows)==38
    for m in ['V6','V6_flip']:
        x,n=score(rows,m)
        assert sum(n)==656
        if m=='V6':
            assert abs(x[:,0].mean()-a['score'])<.00001
    out=Path('outputs/v6')
    out.mkdir(exist_ok=True,parents=True)
    for f in ['v6_resume.pt','v6_best.pt']:shutil.copy2(p/f,out/f)
    for f in ['v6_history.csv','v6_validation.csv']:shutil.copy2(p/f,Path('results/v6')/f)
    print('Verified',s['epoch'],a['epoch'],a['score'])
    main()
if __name__=='__main__':
    verify_saved(Path('.private/saved6'))
