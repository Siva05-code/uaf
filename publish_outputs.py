"""Export training artifacts without MRI images or the input filename manifest."""
from pathlib import Path
import csv
import hashlib
import json
import torch

root = Path('outputs/v2')
dest = root/'public'
dest.mkdir(exist_ok=True)
state = torch.load(root/'uaf_v2_resume.pt',map_location='cpu',weights_only=True)
manifest = state.pop('manifest')
state['manifest_sha256'] = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
assert state['complete'] and state['updates']==31200
best = torch.load(root/'best.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(v,state['best']['weights'][k]) for k,v in best['weights'].items())
torch.save(state,dest/'uaf_v2_resume.pt')
ids={Path(s).name:f"volume-{i:02d}" for i,s in enumerate(manifest['test'],1)}
for name,count in [('test.csv',513),('volume_metrics.csv',171)]:
    with (root/'evaluation'/name).open() as src:
        data=list(csv.DictReader(src))
    assert len(data)==count
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        for row in data:
            row['volume']=ids[row['volume']]
            w.writerow(row)
with (dest/'SHA256SUMS').open('w') as f:
    for p in [root/'best.pt',dest/'uaf_v2_resume.pt',dest/'test.csv',dest/'volume_metrics.csv']:
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p,sep="  ",file=f)
