import torch
from torch import nn

# Linear neural network, with 3 input features and 2 output features.
net = nn.Linear(3, 2)

# Display weights
print("Weights: ")
print(net.weight)

# Display Bias
print("Bias: ")
print(net.bias)
