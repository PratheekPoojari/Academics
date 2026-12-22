import torch
from torch import nn

Shared_layer = nn.Linear(3,2)

# Two variables net1 and net2 share the same Linear Model

net1 = Shared_layer
net2 = Shared_layer

print(net1.weight is net2.weight)
