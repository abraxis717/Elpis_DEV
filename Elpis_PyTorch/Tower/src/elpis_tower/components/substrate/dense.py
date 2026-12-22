import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.config import need

class Dense(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.up=nn.Linear(d,2*h,bias=False);self.down=nn.Linear(h,d,bias=False)
    def forward(self,x):
        g,u=self.up(x).chunk(2,-1);return self.down(F.silu(g)*u)

