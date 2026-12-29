"""Render the study figures and a self-contained HTML paper from aggregate data."""
import base64
import csv
from pathlib import Path
import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("results/ablation")
colors=["#113955","#008679","#bc5218"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#aebbc3","text.color":"#183649","axes.labelcolor":"#183649"})
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def export(fig,name):
    fig.savefig(root/(name+".png"),dpi=200,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)

def paired():
    data=rows(root/"paired_baselines.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,3.3))
    for ax,metric,title in zip(axes,["PSNR","Ek"],["PSNR gain (dB)","Increase in relative k-space error"]):
        for j,method in enumerate(["adjoint","CG-SENSE"]):
            series=[r for r in data if r["metric"]==metric and r["comparator"]==method]
            for i,r in enumerate(series):
                v,l,h=[float(r[k]) for k in ["mean_change","lower95","upper95"]]
                ax.errorbar(v,2-i+.1-.2*j,xerr=[[v-l],[h-v]],fmt="os"[j],capsize=3,
                            color=colors[j],label=method if i==0 else None)
        ax.set_yticks([0,1,2],["8×","6×","4×"])
        ax.set_ylim(-.4,2.4)
        ax.set_xlim(left=0)
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.grid(axis="x",alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(bottom=.23,wspace=.25)
    export(fig,"paired")

def curves():
    series=[rows(Path("results/v2/history.csv"))[:16],rows(root/"uncertainty.csv"),rows(root/"frequency.csv")]
    n = min(map(len,series))
    series = [s[:n] for s in series]
    assert 1<=n<=16 and all([int(r["epoch"]) for r in s]==list(range(1,n+1)) for s in series)
    names=["Full UAF-Net","Without frequency guidance","Without uncertainty branch"]
    fig,axes=plt.subplots(1,2,figsize=(9,3.65))
    for ax,key,title in zip(axes,["PSNR","SSIM"],["Validation PSNR (dB)","Validation SSIM"]):
        for j,s in enumerate(series):
            ax.plot(range(1,n+1),[float(r[key]) for r in s],["-","--","-."][j],lw=2,
                    color=colors[j],label=names[j])
        ax.set_xticks(sorted({1,4,8,12,n}))
        ax.set_xlabel("Epoch")
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(bottom=.25,wspace=.25)
    export(fig,"curves")
    with (root/"matched.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        keys=["PSNR","SSIM","NMSE","Ek"]
        w.writerow(["model","epoch","updates",*keys])
        for name,s in zip(names,series):
            w.writerow([name,n,n*624,*[s[-1][k] for k in keys]])
    return series

def render():
    html=markdown.markdown(Path("paper.md").read_text(),extensions=["tables"])
    for p in [*root.glob("*.png"), *Path("results/v4").glob("*.png"), *Path("results/v6").glob("*.png")]:
        html=html.replace(str(p),"data:image/png;base64,"+base64.b64encode(p.read_bytes()).decode())
    Path("docs/paper.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>UAF-Net | Multicoil knee MRI</title>
<style>
body{max-width:850px;margin:4% auto;padding:0 4%;font:18px/1.6 Georgia,serif;color:#1a3041}
h1,h2,h3,header,table{font-family:system-ui,sans-serif}h1{font-size:clamp(29px,4vw,42px);line-height:1.15}
h2{font-size:23px;border-top:1px solid #ccd9df;padding-top:1em}
a,header{color:#006f66}header{font-size:13px;font-weight:bold;letter-spacing:.12em}
table{font-size:clamp(10px,1.75vw,14px);border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.5em;border-bottom:1px solid #d5dfe4}th:first-child,td:first-child{text-align:left}
th{background:#e9f3f1}img{width:100%;height:auto}p:has(img){break-inside:avoid;font-size:.87em}
@media print{body{font-size:11pt;margin:auto;padding:0}h1{font-size:23pt}h2{font-size:15pt;break-after:avoid}
table{font-size:9pt;break-inside:avoid}a{color:inherit}p{orphans:3;widows:3}}
</style><header>UAF-NET &nbsp; / &nbsp; RESEARCH DRAFT</header><main>"""+html+"</main></html>")
if __name__=="__main__":
    from reporting.architecture import draw
    draw()
    paired()
    curves()
    render()
