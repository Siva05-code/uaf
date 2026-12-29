"""4x refinement of frozen V2 with shared residual U-Net and learned coil maps."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from uaf import transform, cg, operators, crop, norm


def pair_conv(i, o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(8,o),nn.SiLU(),
                         nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(8,o),nn.SiLU())


class SharedDenoiser(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        w=width
        self.first=pair_conv(4,w)
        self.mid=pair_conv(w,2*w)
        self.low=pair_conv(2*w,4*w)
        self.up=pair_conv(6*w,2*w)
        self.last=pair_conv(3*w,w)
        self.head=nn.Conv2d(w,3,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,x):
        a=self.first(x)
        b=self.mid(F.avg_pool2d(a,2))
        c=self.low(F.avg_pool2d(b,2))
        def join(low,high):
            return torch.cat((F.interpolate(low,size=high.shape[-2:],mode='bilinear',align_corners=False),high),1)
        d=self.up(join(c,b))
        return self.head(self.last(join(d,a)))[0]


class Refiner(nn.Module):
    def __init__(self, guided=True, width=48, stages=8, steps=3):
        super().__init__()
        self.guided=guided
        self.steps=steps
        self.denoise=SharedDenoiser(width)
        self.maps=nn.Sequential(nn.Conv2d(2,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,2,3,padding=1))
        nn.init.zeros_(self.maps[-1].weight)
        nn.init.zeros_(self.maps[-1].bias)
        self.attention=nn.Sequential(nn.Conv2d(3,8,1),nn.SiLU(),nn.Conv2d(8,1,1),nn.Sigmoid())
        self.log_mu=nn.Parameter(torch.full((stages,),2.3))
        self.mix=nn.Parameter(torch.full((stages,),-2.0))

    def stage(self,x,s,y,m,mu,mix,radius):
        A,H=operators(s,m)
        if self.guided:
            f=transform(x)
            guide=self.attention(torch.stack([f.abs().log1p(),radius,m.expand_as(radius)]))[0]
            extra=transform(f*guide*(~m),True)
        else:
            extra=H(y)-x
        channels=torch.stack([x.real,x.imag,extra.real,extra.imag])[None]
        a=self.denoise(channels)
        v=4*torch.tanh(a[2])-7
        gate=torch.sigmoid(-v-5.5) if self.guided else 1.
        z=x+gate*.01*torch.complex(a[0],a[1])
        fit=cg(A,H,H(y),z,mu.exp(),self.steps)
        return z+mix.sigmoid()*(fit-z),v

    def forward(self,d,s0,x):
        _,_,y,_,_,m=d
        delta=self.maps(torch.stack([s0.real,s0.imag],1))
        s=s0+.02*torch.complex(delta[:,0],delta[:,1])
        s=s/s.norm(dim=0).clamp_min(1e-7)
        h,w=x.shape
        radius=torch.hypot((torch.arange(h,device=x.device)[:,None]-h//2)/h,
                           (torch.arange(w,device=x.device)-w//2)/w)
        for mu,mix in zip(self.log_mu,self.mix):
            args=(x,s,y,m,mu,mix,radius)
            if self.training:
                x,v=checkpoint(self.stage,*args,use_reentrant=False)
            else:
                x,v=self.stage(*args)
        return x,v


def objective(x,v,d,guided):
    A,_,y,_,t,_=d
    u=crop(x.abs(),t)
    err=u-t
    def avg(a):
        return F.avg_pool2d(a[None,None],7,1)[0,0]
    mx,my=avg(u),avg(t)
    c1,c2=(.01*t.max())**2,(.03*t.max())**2
    ssim=((2*mx*my+c1)*(2*(avg(u*t)-mx*my)+c2)/
          ((mx.square()+my.square()+c1)*(avg(u.square()+t.square())-mx.square()-my.square()+c2)))
    lv=crop(v,t)
    aux=.5*(lv+(-lv).exp()*err.detach().square()).mean() if guided else 0.
    return err.abs().mean()+.1*(1-ssim.mean())+.1*(norm(A(x)-y)/norm(y)).square()+.0005*aux
