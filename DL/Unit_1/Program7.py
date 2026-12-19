import torch

x = torch.tensor([2.0, 4.0, 6.0])
y = x

print("Before Modification:")
print(x)

x.mul_(2)

print("\nAFter Modification:")
print(x)
print(y)
print(x[2].item())
