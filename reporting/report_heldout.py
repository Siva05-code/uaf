"""Generate held-out comparisons and private visual panels from completed jobs."""
from pathlib import Path
import shutil
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.analyze_v6 import read,write,main,out,score

bench=Path('.private/bench6-output')
ext=Path('.private/external6-output')
for root,files in [(bench,['parameters.json','benchmark.csv']),(ext,['external.csv','dispersion.csv'])]:
    for name in files:
        if (root/name).exists():shutil.copy2(root/name,out/name)
main()
names={'center_repeat':'V5 repeated center','V4_control':'V4 control','V6_flip':'V6 flip average'}
def table(rows):
    return '| Model | PSNR (dB) | SSIM | NMSE |\n|---|---:|---:|---:|\n'+''.join(
        f"| {names.get(r['method'],r['method'])} | {float(r['PSNR']):.3f} | {float(r['SSIM']):.4f} | {float(r['NMSE']):.5f} |\n" for r in rows)

def gallery():
    folder=Path('outputs/v6/private_figures')
    folder.mkdir(parents=True,exist_ok=True)
    for idx in [0,6,12]:
        p=ext/f'example{idx}.npz'
        if not p.exists():continue
        d=np.load(p)
        t=d['reference']
        fig,axes=plt.subplots(2,5,figsize=(14,6))
        for j,key in enumerate(['reference','v4','v5','v6','flip']):
            axes[0,j].imshow(d[key]/t.max(),vmin=0,vmax=1,cmap='gray')
            axes[0,j].set_title(['Reference','V4 control','V5','V6','V6 flip average'][j])
            if j:
                im=axes[1,j].imshow(abs(d[key]-t)/t.max(),vmin=0,vmax=.10,cmap='magma')
                axes[1,j].set_title('Absolute error')
            else:
                axes[1,j].imshow(d['sd']/t.max(),vmin=0,vmax=.10,cmap='magma')
                axes[1,j].set_title('Flip dispersion')
        for a in axes.flatten():a.axis('off')
        fig.subplots_adjust(left=.015,right=.93,top=.94,bottom=.08,wspace=.025,hspace=.17)
        fig.colorbar(im,cax=fig.add_axes([.945,.09,.012,.37]),ticks=[0,.05,.10])
        fig.text(.02,.02,'4×  /  Central slice  /  All intensities relative to the reference peak. Lower panels clipped at 0.10.',fontsize=10)
        fig.savefig(folder/f'case_{idx+1:02}.png',dpi=180)
        plt.close(fig)

def report():
    result=read(out/'heldout_summary.csv')
    diff=read(out/'heldout_paired.csv')
    dispersion=read(out/'dispersion.csv')
    assert len(dispersion)==95
    gallery()
    text=f"""## Held-out evaluation

We chose 19 volumes from the [additional multicoil knee collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val) by shuffling sorted paths with seed 20261229 and taking the first 19. Their filenames were disjoint from those in the original 194-volume dataset. This establishes file-level separation only. The collections come from the same data source, and subject identity was not independently verified. Models shared masks within each volume at each acceleration. We used retrospective variable-density sampling with 8% central calibration at every rate. The cohort contains {result[0]['slices']} slices.

### Frozen 4× comparison

"""+table(result)
    for r in diff:
        if r['metric']=='PSNR':
            text+=f"\n{names.get(r['method'],r['method'])} minus {r['reference']} averaged {float(r['change']):+.3f} dB (paired 95% interval {float(r['lower']):+.3f} to {float(r['upper']):+.3f}).\n"
    if any(r['method']=='VarNet' for r in result):
        text+='\nWe used the [official pretrained fastMRI knee VarNet](https://github.com/facebookresearch/fastMRI/blob/main/fastmri_examples/varnet/run_pretrained_varnet_inference.py) with 12 cascades. Its original training distribution and possible overlap with this cohort limit attribution of any differences to architecture alone.\n'
    if (out/'benchmark.csv').exists():
        text+='\n### Acceleration and neighboring-slice sensitivity\n\nWe applied the 4× V5 weights without retraining at higher accelerations. Repeating each central slice three times tests sensitivity to adjacent information at inference. It is not a separately trained single-slice model.\n\n'
        b=read(out/'benchmark.csv')
        times=[]
        for rate in ['4','6','8']:
            records=read(out/f'benchmark_{rate}_summary.csv')
            text+=f'**{rate}×**\n\n'+table(records)+'\n'
            for r in records:
                g=[x for x in b if x['R']==rate and x['method']==r['method']]
                times.append(dict(R=rate,method=r['method'],median_ms_per_slice=np.median([float(x['ms_slice']) for x in g]),peak_increment_MiB=max(float(x['peak_MB']) for x in g)))
        write('timing.csv',times)
        if 'VarNet' in [row['method'] for row in result]:
            speed={t['method']:t['median_ms_per_slice'] for t in times if t['R']=='4'}
            text+=f"At 4× on a Tesla T4, median inference time per slice was {speed['V5']:.1f} ms for V5 and {speed['VarNet']:.1f} ms for pretrained VarNet. V6 timing was not measured. "

        text+='Timing used synchronized GPU forward calls, excluding disk access, input preprocessing and host transfers. The V5 refinement head used batches of up to four slices. Memory values are incremental peak allocations above the input and loaded model footprint.\n'
    cov=np.mean([float(r['coverage']) for r in dispersion])
    corr=np.mean([float(r['corr']) for r in dispersion])
    text+=f'\nAcross held-out volumes, mean flip-dispersion correlation with absolute error was {corr:.3f}. The mean fraction of reference pixels within 1.96 standard deviations was {cov:.1%}. Flip dispersion is an exploratory diagnostic, not a calibrated error distribution.\n'
    (out/'heldout.md').write_text(text)
    p=Path('paper.md')
    s=p.read_text()
    scores={r['method']:float(r['PSNR']) for r in result}
    summary=(f"On 19 additional volumes at 4×, mean volume PSNR was {scores['V5']:.3f} dB for V5, "
             f"{scores['V6']:.3f} dB for single-pass V6 and {scores['V6_flip']:.3f} dB for V6 with flip averaging.")
    conclusion=f"The best V6 mean on the additional cohort was {max(scores['V6'],scores['V6_flip']):.3f} dB at 4×."
    if 'VarNet' in scores:
        extra=f"Pretrained VarNet achieved {scores['VarNet']:.3f} dB on the same masks, exceeding flip-averaged V6 by {scores['VarNet']-scores['V6_flip']:.3f} dB."
        if extra not in s:
            s=s.replace(summary,summary+' '+extra)
            if summary not in s:summary+=' '+extra
    for marker,line in [('## Motivation',summary),('## Reproducibility',conclusion)]:
        if line not in s:
            s=s.replace(marker,'\n'+line+'\n\n'+marker)
    left,right=s.split('## Discussion and limitations',1)
    p.write_text(left.split('## Held-out evaluation')[0]+text+'\n## Discussion and limitations'+right)
if (out/'heldout_summary.csv').exists():report()
