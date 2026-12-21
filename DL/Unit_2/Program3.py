import torch
from torch import nn

net = nn.Sequential(
        nn.Linear(4,6),
        nn.ReLU(),
        nn.Linear(6,3)
)

print(net[0].weight.shape)
print(net[0].bias.shape)

print(net[2].weight.shape)
print(net[2].bias.shape)
