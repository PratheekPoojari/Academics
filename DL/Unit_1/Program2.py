import torch

x = torch.arange(12).reshape(3,4)

print(x[1,2])
print(x[:,1])
print(x[0:2,:])
