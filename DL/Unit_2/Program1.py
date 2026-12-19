import torch
from torch import nn

model = nn.Sequential(
        nn.Linear(3,8),
        nn.ReLU(),
        nn.Linear(8,2)
)

x = torch.randn(4,3)
print(model(x).shape)
