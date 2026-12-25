"""A compact composition-conditioned denoiser for MP-20, designed for CPU."""
import math
import torch
from torch import nn

N=20
def schedule(steps,device="cpu"):
    t=torch.linspace(0,steps,steps+1,device=device)
    f=torch.cos((t/steps+0.008)/1.008*math.pi/2)**2
    return (f/f[0]).clamp(min=0.0001)

def time_features(t,steps):
    p=t.float()[:,None]/steps * torch.tensor([1,2,4,8,16,32],device=t.device)[None]*math.pi
    return torch.cat([torch.sin(p),torch.cos(p)],dim=1)

class Denoiser(nn.Module):
    def __init__(self,hidden=96,steps=64):
        super().__init__(); self.hidden=hidden; self.steps=steps
        self.element=nn.Embedding(119,32,padding_idx=0)
        self.slot=nn.Embedding(N,12)
        self.condition=nn.Sequential(nn.Linear(32+1+6+12,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.first=nn.Sequential(nn.Linear(32+12+3+hidden,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.second=nn.Sequential(nn.Linear(hidden*3,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.coord=nn.Linear(hidden,3)
        self.lattice=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,6))
    def forward(self,z,coords,lattice,t):
        mask=(z>0).unsqueeze(-1); count=mask.sum(1).clamp(min=1).float()
        e=self.element(z)
        pool=(e*mask).sum(1)/count
        g=self.condition(torch.cat([pool,count/N,lattice,time_features(t,self.steps)],dim=-1))
        slot=self.slot(torch.arange(N,device=z.device))[None].expand(z.shape[0],-1,-1)
        h=self.first(torch.cat([e,slot,coords,g[:,None].expand(-1,N,-1)],dim=-1))
        avg=(h*mask).sum(1)/count
        h=h+self.second(torch.cat([h,g[:,None].expand(-1,N,-1),avg[:,None].expand(-1,N,-1)],dim=-1))
        pooled=(h*mask).sum(1)/count
        return self.coord(h)*mask, self.lattice(torch.cat([g,pooled],dim=-1))

def forward_noise(c,l,z,t,alpha,generator=None):
    a=alpha[t]; m=(z>0).unsqueeze(-1)
    ec=torch.randn(c.shape,device=c.device,generator=generator)*m
    el=torch.randn(l.shape,device=l.device,generator=generator)
    ac=a[:,None,None]; al=a[:,None]
    return (ac.sqrt()*c+(1-ac).sqrt()*ec)*m, al.sqrt()*l+(1-al).sqrt()*el,ec,el

def denoise_loss(net,z,c,l,alpha,generator=None):
    t=torch.randint(1,net.steps+1,(len(z),),device=z.device,generator=generator)
    cn,ln,ec,el=forward_noise(c,l,z,t,alpha,generator)
    pc,pl=net(z,cn,ln,t)
    m=z>0
    cl=((pc-ec).square()*m[...,None]).sum()/(3*m.sum().clamp(min=1))
    ll=(pl-el).square().mean()
    return cl+ll,cl,ll

@torch.no_grad()
def sample(net,z,proto_c,proto_l,start,seed=17,from_noise=False):
    """DDIM-style deterministic reverse steps from a noised prototype or noise."""
    net.eval(); device=z.device; alpha=schedule(net.steps,device)
    g=torch.Generator(device=device).manual_seed(seed)
    m=(z>0).unsqueeze(-1)
    if from_noise:
        start=net.steps
        c=torch.randn(proto_c.shape,device=device,generator=g)*m
        l=torch.randn(proto_l.shape,device=device,generator=g)
    elif start>0:
        t=torch.full((len(z),),start,dtype=torch.long,device=device)
        c,l,_,_=forward_noise(proto_c,proto_l,z,t,alpha,g)
    else: return proto_c,proto_l
    for step in range(start,0,-1):
        t=torch.full((len(z),),step,dtype=torch.long,device=device)
        ec,el=net(z,c,l,t)
        a=alpha[step]; b=alpha[step-1]
        c0=((c-(1-a).sqrt()*ec)/a.sqrt()).clamp(-2.5,2.5)
        l0=((l-(1-a).sqrt()*el)/a.sqrt()).clamp(-5,5)
        c=(b.sqrt()*c0+(1-b).sqrt()*ec)*m
        l=b.sqrt()*l0+(1-b).sqrt()*el
    return c,l
