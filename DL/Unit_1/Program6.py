import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = x
x.add_(1)

print(x)
print(y)
print(x.numpy())
print(x[0].item())
