import torch
from torch import nn

loss = nn.CrossEntropyLoss()
input = torch.randn((3, 5, 3), requires_grad=True)
target = torch.randn((3, 5))
target = target.sum(axis=1, dtype=torch.long)

print(loss(input, target).item())
