"""Check the two examples in Chapter 8, one row at a time."""
import torch
from torch import nn

scores = torch.tensor([[0., 0.], [2., 0.]])
targets = torch.tensor([0, 0])
probabilities = scores.softmax(dim=1)
print(probabilities)
print(-probabilities[:, 0].log())
loss_per_row = nn.CrossEntropyLoss(reduction="none")(scores, targets)
print(loss_per_row)
print(nn.CrossEntropyLoss()(scores, targets))
