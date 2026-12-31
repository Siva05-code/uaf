"""Create validation visuals and update the local research draft."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.analyze_attention import read,score,main,out

main()
rows=read(out/'v6_validation.csv')
h=read(out/'v6_history.csv')
v5=score(read('results/v5/validation.csv'),'V5')[0][:,0]
v6=score(rows,'V6')[0][:,0]
flip=score(rows,'V6_flip')[0][:,0]
assert len(h)==17 and np.argmax([float(r['PSNR']) for r in h])==11
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
x=np.arange(1,18)
axes[0].plot(x,[float(r['PSNR']) for r in h],color='#146e6c',marker='o',ms=3)
axes[0].axhline(v5.mean(),ls='--',color='#485369',label='Three-slice baseline')
axes[0].scatter([12],[v6.mean()],color='#b54813',s=45,label='Selected epoch',zorder=4)
axes[0].set(xticks=[1,4,8,12,17],xlabel='Epoch',ylabel='Mean PSNR (dB)')
axes[0].set_title('UAF-Net validation history',loc='left')
axes[0].ticklabel_format(useOffset=False,axis='y')
x=np.arange(1,20)
axes[1].bar(x-.2,v6-v5,width=.4,color='#485369',label='Single pass')
axes[1].bar(x+.2,flip-v5,width=.4,color='#148277',label='Flip average')
axes[1].axhline(0,color='#324050',lw=.8)
axes[1].set(xticks=[1,5,10,15,19],xlabel='Validation volume',ylabel='PSNR change (dB)')
axes[1].set_title('Change from three-slice baseline',loc='left')
for ax in axes:
    ax.legend(frameon=False,fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
fig.tight_layout()
fig.savefig(out/'training.png',dpi=200)
fig.savefig('publication/figures/uaf-net-validation.png',dpi=200)
plt.close(fig)
section="""## V6 five-slice refinement

We initialized a five-slice model from V5 and added learned weights over differences between each slice and the center slice. A zero-initialized convolution preserved the original three-slice prediction before training. Training used a different retrospective 4× mask and up to 16 consecutive slices from each training volume. We excluded the outer two slices on each side of each slab from the targets and used a batch size of four. The V5 loss received an additional normalized squared error term with weight 0.5. The original core and new layers started at learning rates of 0.00003 and 0.0001, respectively. The V2 and V4 stages remained frozen.

Training stopped at epoch 17 after five epochs without improved validation PSNR. We selected epoch 12 and compared a single pass with the mean of four predictions after undoing horizontal and vertical flips. The predictions share one frozen front end. Both methods used the same 656 validation slices as V5.

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 38.305 | 0.9118 | 0.00765 |
| V6 single pass | 38.356 | 0.9122 | 0.00758 |
| V6 flip average | 38.405 | 0.9127 | 0.00753 |

Single-pass V6 improved PSNR over V5 by 0.051 dB (paired 95% interval 0.034 to 0.069). Averaging the four orientations increased the gain to 0.100 dB (0.075 to 0.127). The flip average improved all 19 volumes. Six volumes reached 40 dB, the same count as V5. These validation estimates include checkpoint selection. Additional training, loss changes and wider slice context prevent attributing the entire gain to a single change.

![Validation history and volume-level gains](results/v6/training.png)  
*Figure 4. The left panel shows the 17 completed epochs. The right panel compares the selected V6 checkpoint with V5 using the same validation volumes.*

Flip dispersion correlated weakly with absolute error (mean within-volume correlation 0.281). An interval extending 1.96 flip standard deviations either side of the mean covered only 11.1% of reference intensities on average across volumes. This diagnostic shows that raw flip dispersion is unsuitable as a calibrated uncertainty interval.

V6 stores 3,962,202 parameters including the frozen stages. For one synthetic 15-coil input of 640 × 368 with 320 × 320 output, a single pass required approximately 1,031 GFLOPs in convolutional and linear layers, counting two operations per multiply-accumulate. This estimate excludes Fourier transforms, solver operations and elementwise arithmetic. The frozen front end accounts for 93% of the counted computation.

"""
paper=Path('experiment-history.md')
s=paper.read_text()
a=s.split('## Discussion and limitations')[0].split('## V6 five-slice')[0]
b=s.split('## Discussion and limitations',1)[1]
if 'V6 reached 38.36' not in a:
    a=a.replace('These validation scores include checkpoint selection','V6 reached 38.36 dB with five slices and 38.40 dB with flip averaging. These validation scores include checkpoint selection')
if 'V6 checkpoint' not in b:
    b=b.replace('## Reproducibility\n','## Reproducibility\n\nThe [V6 checkpoint and metrics](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-five-slice/output?scriptVersionId=390068889) were saved as a private Kaggle version.\n')
paper.write_text(a+section+'## Discussion and limitations'+b)
