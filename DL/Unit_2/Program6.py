import torch
from torch import nn

net = nn.Linear(3,2)

nn.init.xavier_uniform_(net.weight)
nn.init.zeros_(net.bias)

print("Weights: ")
print(net.weight)

print("Bias: ")
print(net.bias)
