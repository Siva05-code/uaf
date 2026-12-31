"""Prepare a private Kaggle evaluation with a frozen local checkpoint."""

from pathlib import Path
import hashlib, json, base64, os, torch

folder = Path(".private/eval_v2")
folder.mkdir(parents=True, exist_ok=True)
root = Path("outputs/v2")
resume = torch.load((root / "uaf_v2_resume.pt") if (root / "uaf_v2_resume.pt").exists() else (root / "public/uaf_v2_resume.pt"), map_location="cpu", weights_only=True)
payload = (root / "best.pt").read_bytes()
ck = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
assert resume["complete"] and ck["epoch"] == resume["best"]["epoch"]
assert all(
    torch.equal(t, resume["best"]["weights"][k]) for k, t in ck["weights"].items()
)
split_hash = resume.get("manifest_sha256") or hashlib.sha256(json.dumps(resume["manifest"],sort_keys=True).encode()).hexdigest()
source = (
    Path("uaf.py").read_text()
    + f"""
import hashlib,io,time,base64,csv,json
from pathlib import Path
root=Path('/kaggle/input')
out=Path('/kaggle/working')
groups=split_files(root)
manifest={{k:[str(f.relative_to(root)) for f in v] for k,v in groups.items()}}
assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()=={split_hash!r}
(out/'volumes.json').write_text(json.dumps(manifest))
payload=base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}
ck=torch.load(io.BytesIO(payload),map_location=device,weights_only=True)
verify()
"""
)
body = """model=UAF().to(device)
model.load_state_dict(ck['weights'])
model.eval()
print('Frozen checkpoint epoch',ck['epoch'],hashlib.sha256(payload).hexdigest(),flush=True)
rows=[]
with torch.no_grad():
    for i,path in enumerate(groups['test']):
        for j,offset in enumerate([-3,0,3]):
            for R in [4,6,8]:
                seed=750000+1000*R+i*10+j
                d=sample(path,seed,R,offset=offset)
                A,H,y,b,t,m=d
                sense=cg(A,H,b,torch.zeros_like(b),.01,12)
                start=time.perf_counter()
                x,_,s=model(d)
                elapsed=(time.perf_counter()-start)*1000
                sd=(crop(s,t)*.5).exp()
                err=(crop(x.abs(),t)-t).abs()
                for method,pred in [('adjoint',b),('CG-SENSE',sense),('UAF',x)]:
                    p,ss,n,e=metrics(pred,d)
                    assert np.isfinite([p,ss,n,e]).all()
                    row=dict(volume=path.name,offset=offset,seed=seed,R=R,actual_R=len(m)/int(m.sum()),method=method,PSNR=p,SSIM=ss,NMSE=n,Ek=e,corr='',ratio='',ms='')
                    if method=='UAF':
                        row.update(ms=elapsed,corr=float(torch.corrcoef(torch.stack([err.flatten(),sd.flatten()]))[0,1]),ratio=float(norm(sd)/norm(err)))
                    rows.append(row)
                if offset==0 and i in (0,6,12):
                    np.savez(out/f'case{i}_{R}.npz',target=t.cpu().numpy(),adjoint=crop(b.abs(),t).cpu().numpy(),sense=crop(sense.abs(),t).cpu().numpy(),prediction=crop(x.abs(),t).cpu().numpy(),error=err.cpu().numpy(),sd=sd.cpu().numpy())
        with open(out/'test.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print('Completed volume',i+1,flush=True)
"""
source += body
compile(source, "evaluation", "exec")
(folder / "evaluate.py").write_text(source)
meta = dict(
    id=os.environ["KAGGLE_OWNER"] + "/uaf-v2-final-evaluation",
    title="UAF V2 Final Evaluation",
    code_file="evaluate.py",
    language="python",
    kernel_type="script",
    is_private=True,
    enable_gpu=False,
    enable_internet=False,
    dataset_sources=["arafatshovon/fastmri-knee-multicoil"],
)
(folder / "kernel-metadata.json").write_text(json.dumps(meta))
