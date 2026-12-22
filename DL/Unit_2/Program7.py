import torch
from torch import nn

net = nn.Sequential(
        nn.LazyLinear(8),
        nn.ReLU(),
        nn.LazyLinear(1)
)

x = torch.rand(2, 4)
output = net(x)

print(output.shape)
