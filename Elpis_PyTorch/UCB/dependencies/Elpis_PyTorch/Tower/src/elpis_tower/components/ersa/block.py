import torch
from torch import nn
from elpis_tower.components.ersa.kernel import ERSAMixer
from elpis_tower.components.substrate import Dense

class Block(nn.Module):
    def __init__(self,g):
        super().__init__();self.norm=nn.RMSNorm(g.dim,eps=1e-6);self.ersa=ERSAMixer(g.dim,heads=g.heads,key_dim=g.key,value_dim=g.value,conv_kernel=g.conv,kernel='chunked',scan_block=g.chunk);self.channel_norm=nn.RMSNorm(g.dim,eps=1e-6);self.channel=Dense(g.dim,g.local_width)
    def forward(self,x,cell,tail):
        y,c,t=self.ersa(self.norm(x),cell,tail);x=x+y;return x+self.channel(self.channel_norm(x)),c,t

class State:
    def __init__(self,m,batch=1):
        self.cells=[b.ersa.new_state(batch) for b in m.blocks];self.tails=[b.ersa.new_tail(batch) for b in m.blocks];self.position=0;self.batch=batch
    def nbytes(self):return sum(t.numel()*t.element_size() for t in self.cells+self.tails if t is not None)


