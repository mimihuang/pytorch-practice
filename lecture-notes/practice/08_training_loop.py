import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

train_x = torch.tensor([
    [-3., 0.], [0., -3.], [-2., 0.], [0., -2.],
    [-1., 2.], [2., -1.], [-3., -2.], [-2., -3.],
    [1., 3.], [3., 1.], [0., 2.], [2., 0.],
])
test_x = torch.tensor([
    [-2., 1.], [1., -2.], [0., 3.], [3., 0.],
    [-2., -1.], [-1., -2.], [1., 2.], [2., 1.],
])
train_y = (train_x[:, 0] > train_x[:, 1]).long()
test_y = (test_x[:, 0] > test_x[:, 1]).long()

train_loader = DataLoader(
    TensorDataset(train_x, train_y),
    batch_size=4,
    shuffle=True,
    generator=torch.Generator().manual_seed(336),
)
test_loader = DataLoader(
    TensorDataset(test_x, test_y), batch_size=4, shuffle=False
)

model = nn.Linear(2, 2)
nn.init.zeros_(model.weight)
nn.init.zeros_(model.bias)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

def train_one_epoch(loader, model, loss_fn, optimizer):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(batch_y)
        sample_count += len(batch_y)
    return loss_sum / sample_count

def accuracy(loader, model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            logits = model(batch_x)
            predicted = logits.argmax(dim=1)
            correct += (predicted == batch_y).sum().item()
            total += len(batch_y)
    return correct / total

print(f"Initial test accuracy: {accuracy(test_loader, model):.0%}")

for epoch in range(1, 16):
    train_loss = train_one_epoch(train_loader, model, loss_fn, optimizer)
    if epoch in (1, 5, 10, 15):
        print(f"Epoch {epoch:2d} | train loss {train_loss:.4f}")

print(f"Final test accuracy: {accuracy(test_loader, model):.0%}")
