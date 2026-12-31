import torch,runpy
torch.set_num_threads(2)
j=runpy.run_path('.private/v6/job.py')
w=torch.load('outputs/v5/v5_best.pt',weights_only=True,map_location='cpu')['weights']
model=j['V6'](w)
s=torch.rand(6,6,60,61)
ids=torch.arange(6)
x=j['five'](s,ids)
assert torch.equal(x[:,10:15],s[:,:5])
with torch.no_grad():
    ref=model.core(j['adjacent'](s[:,:5],ids))
    torch.testing.assert_close(model(x),ref)
    pred,sd=j['predict6'](model,s,True)
    assert torch.isfinite(sd).all()
model.train()
loss=j['v5_loss'](model(x),s[:,5])
loss.backward()
print('V5 transfer and gradients verified',torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True))
