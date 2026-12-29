"""Build the paired figure and a self-contained comparison in the project dashboard."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("results/v4")
with (root / "validation.csv").open() as f:
    rows = list(csv.DictReader(f))
keys = ["V2", "guided", "control"]
labels = ["V2", "V4 guided", "V4 control"]
colors = ["#334760", "#008674", "#b94c13"]
metrics = ["PSNR", "SSIM", "NMSE"]
assert len(rows) == 57
values = np.empty((19, 3, 3))
sizes = []
for i in range(19):
    group = {r["method"]: r for r in rows if int(r["volume"]) == i}
    assert set(group) == set(keys)
    assert len({r["slices"] for r in group.values()}) == 1
    sizes.append(int(group["V2"]["slices"]))
    for j,k in enumerate(keys):
        assert int(group[k]["epoch"]) == 12
        values[i,j] = [float(group[k][m]) for m in metrics]
assert sum(sizes) == 656 and np.isfinite(values).all()
p = values[:,:,0]
fig,axes=plt.subplots(1,2,figsize=(9,3.5),gridspec_kw={"width_ratios":[1.1,1]})
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
    ax.set_xticks([1,5,10,15,19])
    ax.set_xlabel("Validation volume")
x=np.arange(1,20)
for j in [0,2,1]:
    axes[0].scatter(x,p[:,j],color=colors[j],s=[25,20,42][j],marker=["o","x","s"][j],label=labels[j])
axes[0].set_title("4× volume PSNR (dB)",loc="left",fontsize=11)
axes[0].legend(loc="lower right",fontsize=8,frameon=False)
axes[1].axhline(0,color="#334760",lw=1)
delta=p[:,1]-p[:,2]
axes[1].bar(x,delta,color=np.where(delta>0,colors[1],colors[2]))
axes[1].set_title("Guided minus control (dB)",loc="left",fontsize=11)
fig.tight_layout()
fig.savefig(root/"volume_pairs.png",dpi=200)
plt.close(fig)
path=Path("docs/index.html")
s=path.read_text().replace("UAF-Net V2 · Knee MRI results","UAF-Net · Knee MRI results")
a=s.index("<main>")+6
b=s.index("<article><h2>Reconstruction quality",a)
section="""<article id="v4"><h2>4× full-volume validation</h2>
<p>19 validation volumes · 656 slices · 12 refinement epochs</p>
<table><thead><tr><th>Model</th><th>PSNR (dB) ↑</th><th>SSIM ↑</th><th>NMSE ↓</th></tr></thead><tbody id="v4table"></tbody></table>
<p><label>View <select id="volume"><option value="-1">Mean across volumes</option></select></label></p>
<p id="v4delta" aria-live="polite"></p>
<p>Both refiners used frozen V2 predictions. The control omitted the additional frequency attention and uncertainty gate. Training decisions used slices from these validation volumes. <a href="paper.html">Read the research draft</a>.</p>
<script>
(()=>{
const values=VALUES, sizes=SIZES, labels=LABELS;
const select=document.getElementById('volume');
sizes.forEach((n,i)=>select.add(new Option('Volume '+(i+1)+' · '+n+' slices',i)));
function draw(){
 const v=+select.value;
 const scores=v<0 ? values[0].map((r,j)=>r.map((_,k)=>values.reduce((a,x)=>a+x[j][k],0)/values.length)) : values[v];
 document.getElementById('v4table').innerHTML=scores.map((r,i)=>'<tr><td>'+labels[i]+'</td>'+r.map((n,j)=>'<td>'+n.toFixed(3+j)+'</td>').join('')+'</tr>').join('');
 const diff=j=>{const d=scores[1][0]-scores[j][0];return (d>0?'+':'')+d.toFixed(3)+' dB'};
 document.getElementById('v4delta').textContent='V4 guided compared with V2 '+diff(0)+' · Compared with the control '+diff(2);
}
select.onchange=draw;draw();
})();
</script></article>
"""
if Path('results/v5/validation.csv').exists():
    with open('results/v5/validation.csv') as f:
        v5=sorted([r for r in csv.DictReader(f) if r['method']=='V5'],key=lambda r:int(r['volume']))
    assert [int(r['slices']) for r in v5]==sizes
    values=np.concatenate([values,np.array([[float(r[k]) for k in metrics] for r in v5])[:,None,:]],axis=1)
    labels.append('V5 multislice')
    section=section.replace('12 refinement epochs','V4 epoch 12 · V5 epoch 32').replace('Both refiners','Both V4 refiners').replace('Training decisions','V5 used adjacent slices and the V4 control. Training decisions').replace('scores[1][0]-scores[j][0]','scores[3][0]-scores[j][0]').replace('V4 guided compared with V2','V5 compared with V2')
    s=s.replace('V4 volume validation and V2 retrospective results','V5 and V4 volume validation · V2 retrospective results')
    a=s.index("<main>")+6
    b=s.index("<article><h2>Reconstruction quality",a)
if Path('results/v6/v6_validation.csv').exists():
    with open('results/v6/v6_validation.csv') as f:
        data6=list(csv.DictReader(f))
    for key,label in [('V6','V6 single pass'),('V6_flip','V6 flip average')]:
        rr=sorted([r for r in data6 if r['method']==key],key=lambda r:int(r['volume']))
        assert [int(r['slices']) for r in rr]==sizes
        values=np.concatenate([values,np.array([[float(r[k]) for k in metrics] for r in rr])[:,None,:]],axis=1)
        labels.append(label)
    section=section.replace('V5 epoch 32','V5 epoch 32 · V6 epoch 12').replace('scores[3][0]-scores[j][0]','scores[5][0]-scores[j][0]').replace('V5 compared with V2','V6 flip average compared with V2').replace('Compared with the control','Compared with V5').replace('diff(2)','diff(3)').replace('Training decisions','V6 combined five slices. Flip averaging uses four orientations. Training decisions')
    s=s.replace('V5 and V4 volume validation · V2 retrospective results','V6 volume validation · V2–V5 comparisons')
    a=s.index("<main>")+6
    b=s.index("<article><h2>Reconstruction quality",a)
held=Path('results/v6/heldout_summary.csv')
if held.exists():
    with held.open() as f:
        rows=list(csv.DictReader(f))
    section+='<article><h2>Held-out evaluation · 4×</h2><p>19 additional volumes · '+rows[0]['slices']+' slices. Each volume has equal weight. Filenames were disjoint. Patient overlap remains unknown.</p><table><thead><tr><th>Model</th><th>PSNR (dB)</th><th>SSIM</th><th>NMSE</th></tr></thead><tbody>'
    for row in rows:
        name=row['method'].replace('V6_flip','V6 flip average').replace('_',' ')
        section+=f"<tr><td>{name}</td><td>{float(row['PSNR']):.3f}</td><td>{float(row['SSIM']):.4f}</td><td>{float(row['NMSE']):.5f}</td></tr>"
    section+='</tbody></table></article>'
s=s[:a]+section.replace("VALUES",json.dumps(values.tolist())).replace("SIZES",json.dumps(sizes)).replace("LABELS",json.dumps(labels))+s[b:]
s=s.replace("UAF-Net V2 reconstruction results","UAF-Net reconstruction results").replace("Reconstruction quality</h2>","Reconstruction quality · V2 retrospective slices</h2>")
s=s.replace("19 reserved volumes · 57 slices · 3 acceleration factors","V4 volume validation and V2 retrospective results")
path.write_text(s)
