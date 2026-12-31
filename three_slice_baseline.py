"""V5 adjacent-slice magnitude refinement of the frozen V4 control at 4x."""
import torch
from torch import nn
import torch.nn.functional as F
from uaf import crop, transform


class BandBlock(nn.Module):
    """Learn channel weights from low, mid and high spatial-frequency energy."""
    def __init__(self, width):
        super().__init__()
        self.body=nn.Sequential(nn.GroupNorm(8,width),nn.Conv2d(width,width,3,padding=1),
                                nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
        self.weights=nn.Sequential(nn.Linear(3*width,width//4),nn.SiLU(),
                                   nn.Linear(width//4,3*width),nn.Sigmoid())

    def forward(self,x):
        y=self.body(x)
        mid=F.avg_pool2d(y,3,1,1,count_include_pad=False)
        low=F.avg_pool2d(mid,5,1,2,count_include_pad=False)
        bands=torch.cat((low,mid-low,y-mid),1)
        w=self.weights(bands.abs().mean((-2,-1)))[:,:,None,None]
        return x+sum((bands*w).chunk(3,dim=1))


class V5(nn.Module):
    def __init__(self,w=48):
        super().__init__()
        self.enc=nn.ModuleList()
        for i in range(3):
            c=w*2**i
            self.enc.append(nn.Sequential(nn.Conv2d(c//2 if i else 15,c,3,2 if i else 1,1),
                                          BandBlock(c)))
        self.center=nn.Sequential(BandBlock(4*w),BandBlock(4*w))
        self.dec=nn.ModuleList([nn.Sequential(nn.Conv2d(3*c,c,1),BandBlock(c)) for c in (2*w,w)])
        self.head=nn.Conv2d(w,1,3,padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,a):
        # Channels 5:10 are the central slice. Input has no RSS reference.
        x=a
        skips=[]
        for enc in self.enc:
            x=enc(x)
            skips.append(x)
        x=self.center(x)
        for dec,skip in zip(self.dec,skips[-2::-1]):
            x=dec(torch.cat((F.interpolate(x,size=skip.shape[-2:],mode='bilinear',
                                          align_corners=False),skip),1))
        return (a[:,5]+.03*self.head(x)[:,0].float()).clamp_min(0)


@torch.no_grad()
def features(d,s,base,control):
    A,H,y,b,t,_=d
    init=base(d)[0]
    x=control(d,s,init)[0]
    rss=transform(y,True).norm(dim=0)
    stack=torch.stack((x.abs(),init.abs(),rss,b.abs(),H(A(x)-y).abs()))
    return crop(stack,t)


def adjacent(slab,idx):
    # Clamp at volume boundaries. Never use slices from a different volume.
    ids=torch.stack(((idx-1).clamp_min(0),idx,(idx+1).clamp_max(len(slab)-1)),1)
    return slab[ids].flatten(1,2)


def v5_loss(pred,t):
    diff=pred-t
    def avg(x):
        return F.avg_pool2d(x[:,None],7,1)[:,0]
    a,b=avg(pred),avg(t)
    peak=t.amax((-2,-1),keepdim=True).clamp_min(1e-6)
    c1,c2=(.01*peak)**2,(.03*peak)**2
    ssim=((2*a*b+c1)*(2*(avg(pred*t)-a*b)+c2)/
          ((a.square()+b.square()+c1)*((avg(pred.square()+t.square())-a.square()-b.square()).clamp_min(0)+c2)))
    freq=torch.fft.rfft2(diff,norm='ortho').abs().mean()
    nmse=(diff.square().mean((-2,-1))/t.square().mean((-2,-1)).clamp_min(1e-7)).mean()
    return diff.abs().mean()+.4*nmse+.06*(1-ssim.mean())+.05*freq
