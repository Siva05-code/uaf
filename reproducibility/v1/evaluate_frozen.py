model=UAF().to(device)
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
                x,_,s=model(d)
                sd=(crop(s,t)*.5).exp()
                err=(crop(x.abs(),t)-t).abs()
                for method,pred in [('adjoint',b),('CG-SENSE',sense),('UAF',x)]:
                    p,ss,n,e=metrics(pred,d)
                    assert np.isfinite([p,ss,n,e]).all()
                    row=dict(volume=path.name,offset=offset,seed=seed,R=R,actual_R=len(m)/int(m.sum()),method=method,PSNR=p,SSIM=ss,NMSE=n,Ek=e,corr='',ratio='')
                    if method=='UAF':
                        row.update(corr=float(torch.corrcoef(torch.stack([err.flatten(),sd.flatten()]))[0,1]),ratio=float(norm(sd)/norm(err)))
                    rows.append(row)
                if i==0 and offset==0:
                    np.savez(out/f'test_{R}.npz',target=t.cpu().numpy(),adjoint=crop(b.abs(),t).cpu().numpy(),sense=crop(sense.abs(),t).cpu().numpy(),prediction=crop(x.abs(),t).cpu().numpy(),error=err.cpu().numpy(),sd=sd.cpu().numpy())
        with open(out/'test.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print('Completed volume',i+1,flush=True)
