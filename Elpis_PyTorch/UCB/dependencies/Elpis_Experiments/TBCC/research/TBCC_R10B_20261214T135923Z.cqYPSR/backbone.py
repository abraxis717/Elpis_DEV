import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
 def __init__(self,d=32,window=16):
  super().__init__();self.window=window;self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d));self.bias=nn.Parameter(torch.zeros(4,window))
 def forward(self,h):
  b,t,d=h.shape;q,k,v=self.qkv(self.norm(h)).reshape(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0);pos=torch.arange(t,device=h.device);dist=pos[:,None]-pos[None,:];bias=self.bias[:,dist.clamp(0,self.window-1)].masked_fill((dist<0)|(dist>=self.window),float('-inf'));a=F.scaled_dot_product_attention(q,k,v,attn_mask=bias);h=h+self.out(a.transpose(1,2).reshape(b,t,d));return h+self.ff(self.n2(h))

class Model(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm;self.emb=nn.Embedding(257,32);self.proj=nn.Linear(91,32,bias=False);self.block=Block();self.readout=nn.Linear(32,8);self.norm=nn.LayerNorm(32);self.w=nn.Parameter(torch.randn(4,5,6)*.12)
 def features(self,z):
  h,r,x=z[...,:24],z[...,24:64],z[...,64:].reshape(*z.shape[:-1],3,5)
  if self.arm=='local':
   r=torch.zeros_like(r);x=x.clone();x[...,1:4]=0 # preserve local channels and domain descriptors
  v=torch.einsum('...di,oin->...don',x,self.w);g=(.5*(v+v*v+v*v*v)).sum(-1)
  if self.arm=='inter_raw':g=g*0
  return torch.cat([h,r,x.flatten(-2),g.flatten(-2)],-1),g
 def forward(self,b,z,ablate=False,native_g=None):
  f,g=self.features(z)
  if native_g is not None:f=torch.cat([f[...,:-12],native_g.flatten(-2)],-1)
  c=self.proj(f);c=c*0 if ablate else c;h=self.emb(b)
  if self.arm in ('local','input'):h=h+c
  h=self.block(h)
  if self.arm in ('inter','inter_raw'):h=h+c
  h=self.block(h);h=self.norm(h)
  if self.arm=='late':h=h+c
  return self.readout(h)
