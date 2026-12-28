import sys,csv,math,statistics,json,base64,io
from pathlib import Path
import torch,numpy as np
from torch import nn
from PIL import Image,ImageDraw
root=Path(sys.argv[1])
def read(p):
    return list(csv.DictReader(open(p)))
hist=read(root/'history.csv')
rows=read(root/'validation.csv')
sweep=read(root/'sweep.csv')
src=Path(__file__).with_name('train_uaf.py').read_text()
exec(src[src.index("variant='full'"):src.index('import time')])
ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
model=UAF()
model.load_state_dict(ck['weights'])
assert all(torch.isfinite(p).all() for p in model.parameters())
assert ck['score']==min(float(r['score']) for r in hist)
print('best',ck['epoch'],'mu',[round(float(b.log_mu.detach().exp()),3) for b in model.blocks])
split=json.load(open('outputs/v1/tuned_gpu_output/volumes.json'))
if (root/'volumes.json').exists(): assert split==json.load(open(root/'volumes.json'))
names=[Path(f).name for f in split['val']]
assert len(rows)==96
assert {(r['volume'],r['method'],r['R']) for r in rows}=={(v,m,str(R)) for v in names[3:] for m in ['adjoint','tuned'] for R in [4,6,8]}
previous=read('outputs/v1/pilot_comparison.csv')
fields=['PSNR','SSIM','NMSE','Ek']
summ=[]
for cohort in ['matched','fresh']:
 for R in ['4','6','8']:
    subset=[r for r in rows if r['cohort']==cohort and r['R']==R]
    methods=['adjoint','tuned']
    if cohort=='matched':
        old=[r for r in previous if r['noise']=='native' and r['R']==R]
        assert {(r['volume'],r['seed']) for r in old}=={(r['volume'],r['seed']) for r in subset}
        subset+= [r for r in old if r['method']=='full']
        methods.insert(1,'full')
    for method in methods:
        group=[r for r in subset if r['method']==method]
        assert len(group)==(5 if cohort=='matched' else 11)
        metrics={k:round(statistics.mean(float(r[k]) for r in group),5) for k in fields}
        assert all(math.isfinite(x) for x in metrics.values())
        summ.append(dict(cohort=cohort,R=R,method=method,**metrics))
        print(cohort,R,method,*metrics.values())
with (root/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summ[0]))
 w.writeheader()
 w.writerows(summ)
def table(data,keys):
 return '<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+(f"{float(r[k]):.5f}" if k in fields+['loss','score'] else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in data)+'</table>'
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>UAF-Net training</title><style>body{margin:4% auto;max-width:920px;font:16px/1.55 system-ui;color:#162f42;padding:1em}h1{font-size:2.25em}h2{margin-top:1.8em}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:clamp(10px,1.6vw,15px)}td,th{padding:6px;text-align:right;border-bottom:1px solid #ddd}th{background:#164b58;color:white}img{width:100%}b{color:#076954}</style><b>PHASE 2 · MULTICOIL KNEE MRI</b><h1>UAF-Net training results</h1>"""
html+=f"<p>{root.name} · {sum(int(r['n']) for r in hist)} training updates · Best checkpoint at epoch {ck['epoch']}. The 19 test volumes were excluded. This is retrospective validation with one central slice per volume.</p>"
html+='<h2>Validation on 11 additional volumes</h2><p>These slices were excluded from checkpoint selection. Higher PSNR and SSIM are better. Lower NMSE and relative measured k-space error (Ek) are better.</p>'+table([r for r in summ if r['cohort']=='fresh'],['R','method']+fields)
html+='<h2>Comparison on five earlier validation slices</h2><p>Full denotes the previous CPU pilot. The masks and volumes match. These slices also contributed to model selection, so this comparison is exploratory.</p>'+table([r for r in summ if r['cohort']=='matched'],['R','method']+fields)
html+='<h2>Initial data consistency sweep</h2><p>Four validation slices, before training. The selection score is NMSE + 0.06 × (1 − SSIM) + 0.12 × Ek. Lower is better.</p>'+table(sweep,['mu']+fields+['score'])
html+='<h2>Training history</h2><p>Checkpoint selection used eight 4× validation slices. Training rotated through 4×, 6× and 8× sampling with changing masks.</p>'+table(hist,['epoch','n','loss']+fields+['score'])
html+='<h2>Reconstruction examples</h2><p>One additional validation volume. The first three panels share the reference peak. Absolute errors are amplified fivefold. Uncertainty remains experimental.</p>'
for R in [4,6,8]:
 d=np.load(root/f'fresh_{R}.npz')
 np.testing.assert_allclose(d['error'],abs(d['prediction']-d['target']))
 im=Image.new('RGB',(1280,350),'#142b39')
 for i,key in enumerate(['target','adjoint','prediction','error']):
    v=d[key]/d['target'].max()*(5 if key=='error' else 1)
    im.paste(Image.fromarray((np.clip(v,0,1)*255).astype('uint8')),(320*i,30))
    ImageDraw.Draw(im).text((320*i+8,7),key.upper(),'white')
 im.save(root/f'preview_{R}.png')
 html+=f'<h3>{R}× acceleration</h3><img alt="MRI reconstruction comparison" src="data:image/png;base64,'+base64.b64encode((root/f'preview_{R}.png').read_bytes()).decode()+'">'
(root/'report.html').write_text(html)
