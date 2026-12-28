from pathlib import Path
import csv,statistics,json,math,base64,io
import numpy as np
from PIL import Image,ImageDraw
folder=Path('outputs/v1/heldout')
g=Path('outputs/v1/tuned_gpu_output')
read=lambda p:list(csv.DictReader(p.open()))
rows=read(folder/'test.csv')
manifest=json.load(open(folder/'volumes.json'))
names=[Path(p).name for p in manifest['test']]
assert len(names)==19 and len(rows)==513
assert manifest==json.load(open('outputs/v1/tuned_gpu_output/volumes.json'))
keys={(r['volume'],int(r['offset']),int(r['R']),r['method']) for r in rows}
methods=['adjoint','CG-SENSE','UAF']
assert keys=={(name,j,R,m) for name in names for j in [-3,0,3] for R in [4,6,8] for m in methods}
for r in rows:
 assert int(r['seed'])==750000+int(r['R'])*1000+names.index(r['volume'])*10+[-3,0,3].index(int(r['offset']))
fields=['PSNR','SSIM','NMSE','Ek']
summary=[]
byvol=[]
diff=[]
for R in [4,6,8]:
 for m in methods:
    for name in names:
        rr=[r for r in rows if r['R']==str(R) and r['method']==m and r['volume']==name]
        byvol.append(dict(R=R,method=m,volume=name,**{k:statistics.mean(float(r[k]) for r in rr) for k in fields}))
    a=byvol[-len(names):]
    summary.append(dict(R=R,method=m,**{k:round(statistics.mean(r[k] for r in a),5) for k in fields}))
    assert all(math.isfinite(r[k]) for k in fields for r in a)
 val=lambda m:np.array([r['PSNR'] for r in byvol if r['method']==m and r['R']==R])
 d=val('UAF')-val('adjoint')
 boot=np.random.default_rng(42).choice(d,(10000,len(d))).mean(1)
 lo,hi=np.quantile(boot,[.025,.975])
 diff.append(dict(R=R,delta_dB=round(d.mean(),3),lower=round(lo,3),upper=round(hi,3),wins=int((d>0).sum())))
for name,values in [('summary',summary),('volume_metrics',byvol),('paired',diff)]:
 with (folder/(name+'.csv')).open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(values[0]))
    writer.writeheader()
    writer.writerows(values)
def table(rows):
 return '<table><tr>'+''.join('<th>'+k+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table>'
html=(g/'report.html').read_text().split('<h2>Validation on')[0]
html=html.replace('The 19 test volumes were excluded. This is retrospective validation with one central slice per volume.','Model selection used 8 validation slices. The selected weights were frozen before the separate test below.')
html+='<h2>Reserved volume results</h2><p>19 volumes × three slices at center offsets −3, 0 and +3. Results are averaged within volumes and then across volumes. Higher PSNR and SSIM are better. Lower NMSE and relative measured k-space error (Ek) are better.</p>'+table(summary)
html+='<p>UAF-Net improved mean PSNR, SSIM and NMSE over both baselines at each acceleration. It also had the highest measured k-space error at each acceleration. At 4×, Ek increased from 0.15944 for the adjoint to 0.17159 for UAF-Net. The accuracy gains therefore come with a measurement fidelity cost.</p>'
html+='<h2>Paired PSNR gain over adjoint</h2><p>95% percentile intervals from 10,000 paired bootstrap samples of volumes. Wins count volumes with positive mean gain out of 19.</p>'+table(diff)
html+='<h2>Uncertainty diagnostics</h2><p>Mean pixel correlation with absolute error and mean predicted RMS standard deviation divided by observed RMSE. Ratios above 1 indicate overestimation. A ratio above 1 and weak pixel correlations indicate that these uncertainty maps should not be interpreted as reliable confidence estimates.</p>'+table([dict(R=R,**{k:round(statistics.mean(float(r[k]) for r in rows if r['method']=='UAF' and int(r['R'])==R),4) for k in ['corr','ratio']}) for R in [4,6,8]])
html+='<h2>Example from the first reserved volume</h2><p>Central slice. Images share a reference peak and absolute errors are amplified fivefold.</p>'
for R in [4,6,8]:
 d=np.load(folder/f'test_{R}.npz')
 np.testing.assert_allclose(abs(d['prediction']-d['target']),d['error'])
 im=Image.new('RGB',(1600,350),'#103846')
 for i,key in enumerate(['target','adjoint','sense','prediction','error']):
    im.paste(Image.fromarray((np.clip(d[key]*(5 if i==4 else 1)/d['target'].max(),0,1)*255).astype('uint8')),(i*320,30))
    ImageDraw.Draw(im).text((i*320+8,8),['REFERENCE','ADJOINT','CG-SENSE','UAF-NET','ERROR x5'][i],'white')
 im.save(folder/f'reconstruction_{R}.png')
 html+=f'<h3>{R}×</h3><img alt="Reconstruction and error" src="data:image/png;base64,'+base64.b64encode((folder/f'reconstruction_{R}.png').read_bytes()).decode()+'">'
html+='<h2>Limits</h2><p>Retrospective masks on a filename-level split. Subject independence and official partitions are unverified. Central slices do not cover whole volumes. No test-time noise was added. This study cannot establish clinical performance or a direct improvement over single-coil PIDR.</p></html>'
Path('outputs/v1/UAF_Results.html').write_text(html)
print(summary,diff)
