"""A worked solution to Exercise 8.3."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

x = torch.tensor([[2., 0.], [0., 2.], [3., 1.], [1., 3.],
                  [0., -1.], [-1., 0.]])
y = (x[:, 0] > x[:, 1]).long()
loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
model = nn.Linear(2, 2)
nn.init.zeros_(model.weight)
nn.init.zeros_(model.bias)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

updates = 0
for epoch in range(1, 4):
    model.train()
    total = 0.0
    for inputs, labels in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), labels)
        loss.backward()
        optimizer.step()
        updates += 1
        total += loss.item() * len(labels)
    print(epoch, round(total / len(x), 4))

model.eval()
with torch.no_grad():
    unseen = torch.tensor([[4., 1.], [1., 4.]])
    predictions = model(unseen).argmax(dim=1)
print("Updates:", updates)
print("Predictions:", predictions.tolist())
