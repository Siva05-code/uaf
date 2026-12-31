"""Synthetic data tests for the combined script, including the frozen front end."""
import runpy
from pathlib import Path
import torch
import numpy as np
import tempfile
import h5py

torch.set_num_threads(2)
torch.manual_seed(42)
job=runpy.run_path('.private/v5/job.py')
base=job['UAF']().eval()
base.load_state_dict(torch.load('outputs/v2/best.pt',map_location='cpu',weights_only=True)['weights'])
control=job['Refiner'](False).eval()
control.load_state_dict(torch.load('outputs/v4/control_epoch12.pt',map_location='cpu',weights_only=True)['weights'])
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'synthetic.h5'
    k=torch.randn(5,4,64,64,dtype=torch.complex64)
    with h5py.File(p,'w') as h:
        h['kspace']=k.numpy()
        h['reconstruction_rss']=job['transform'](k,True).norm(dim=1).numpy()
    slab,scale=job['prepare_volume'](p,42,0,5,base,control)
    x=job['adjacent'](slab[:,:5],torch.tensor([0,2,4]))
    assert torch.equal(x[0,:5],slab[0,:5]) and torch.equal(x[-1,-5:],slab[-1,:5])
    model=job['V5']()
    opt=torch.optim.AdamW(model.parameters(),lr=1.5e-4)
    first=job['assess'](model,[(slab,scale)],True)
    assert np.allclose(first[0][3:],first[1][3:])
    model.train()
    for step in range(2):
        pred=model(x)
        loss=job['v5_loss'](pred,slab[[0,2,4],5])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    print('Initial and updated scores',first,job['assess'](model,[(slab,scale)],True))
