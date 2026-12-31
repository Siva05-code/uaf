"""Count real convolution/linear MACs only, using a synthetic 15-coil example."""
import csv
from pathlib import Path
import torch
import uaf
from sensitivity_refiner import Refiner
from three_slice_baseline import V5, features
from five_slice_attention import V6

torch.set_num_threads(4)
torch.manual_seed(42)
out=Path('results/v6')
out.mkdir(exist_ok=True,parents=True)
counts={}
def count(m,inputs,y):
    per_output=m.weight[0].numel()
    counts['mac']+=y.numel()*per_output

@torch.no_grad()
def measure():
    h,w=640,368
    s=torch.randn(15,h,w,dtype=torch.complex64)
    s=s/s.norm(dim=0)
    m=torch.arange(w)%4==0
    A,H=uaf.operators(s,m)
    y=A(torch.rand(h,w))
    d=(A,H,y,H(y),torch.rand(320,320),m)
    base=uaf.UAF().eval()
    ctrl=Refiner(False).eval()
    v5=V5().eval()
    v6=V6(v5.state_dict()).eval()
    for net in (base,ctrl,v5,v6):
        for layer in net.modules():
            if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear)):
                layer.register_forward_hook(count)
    counts['mac']=0
    x=features(d,s,base,ctrl)
    common=counts['mac']
    rows=[]
    for label,net,n in [('V5',v5,3),('V6',v6,5)]:
        counts['mac']=0
        net(x.repeat(n,1,1)[None])
        params=sum(p.numel() for block in (base,ctrl,net) for p in block.parameters())
        rows.append([label,params,common,counts['mac'],(common+counts['mac'])*2/1e9])
    with (out/'compute.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','stored_parameters','front_MAC','head_MAC','conv_linear_GFLOP'])
        writer.writerows(rows)
    print(rows)

if __name__=='__main__':
    measure()
