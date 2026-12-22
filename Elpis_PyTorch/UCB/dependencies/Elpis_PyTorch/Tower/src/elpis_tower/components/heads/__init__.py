"""Tied readout with no duplicate parameter registration."""
from torch import nn
from torch.nn import functional as F

class TiedReadout(nn.Module):
    def forward(self, hidden, embedding):
        return F.linear(hidden, embedding.weight)
