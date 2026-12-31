"""Five-slice, attention-weighted refinement initialized from V5."""
import torch
from torch import nn
from three_slice_baseline import V5


class V6(nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.core=V5()
        self.core.load_state_dict(weights)
        self.attn=nn.Sequential(nn.Conv2d(25,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,5,1))
        self.fuse=nn.Conv2d(25,15,3,padding=1)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self,x):
        n,_,h,w=x.shape
        center=x[:,10:15]
        contrasts=(x.reshape(n,5,5,h,w)-center[:,None]).flatten(1,2)
        attn=self.attn(contrasts).softmax(1)
        weighted=contrasts.reshape(n,5,5,h,w)*attn[:,:,None]
        return self.core(x[:,5:20]+self.fuse(weighted.flatten(1,2)))


def five(slab,idx):
    ids=(idx[:,None]+torch.arange(-2,3)).clamp(0,len(slab)-1)
    return slab[ids,:5].flatten(1,2)


@torch.no_grad()
def predict6(net,slab,ensemble=False):
    net.eval()
    preds=[]
    std=[]
    for idx in torch.arange(len(slab)).split(4):
        a=five(slab,idx).to(next(net.parameters()).device).float()
        ys=[net(a)]
        if ensemble:
            for dims in [(-1,),(-2,),(-1,-2)]:
                ys.append(net(a.flip(dims)).flip(dims[-len(dims):]))
        ys=torch.stack(ys)
        preds.append(ys.mean(0).cpu())
        std.append(ys.std(0,unbiased=False).cpu())
    return torch.cat(preds),torch.cat(std)
