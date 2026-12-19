import torch
from torch.utils.data import TensorDataset, DataLoader

x = torch.randn(100,3)
print("Input Dataset (100 Samples with 3 Features): ")
print(x)
y = (x[:,0] + x[:,1] > 0).long()

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

for xb, yb in loader:
    print(xb.shape, yb.shape)
    break
