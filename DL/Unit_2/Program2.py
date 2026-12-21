import torch
from torch import nn

net = nn.Sequential(
        nn.Linear(3,8),
        nn.ReLU(),
        nn.Linear(8,1)
)

print(net)
