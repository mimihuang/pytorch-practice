import torch
from torch.utils.data import DataLoader, Dataset

class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

features = torch.arange(1, 16, dtype=torch.float32).reshape(5, 3)
labels = torch.tensor([3, 2, 0, 1, 3], dtype=torch.long)
dataset = FeatureDataset(features, labels)

sample, label = dataset[1]   # tensor([4., 5., 6.]), tensor(2)
loader = DataLoader(dataset, batch_size=2, shuffle=False)

feature_batches, label_batches = [], []
for batch_x, batch_y in loader:
    print(batch_x.shape, batch_y.tolist())
    feature_batches.append(batch_x)
    label_batches.append(batch_y)

assert torch.equal(torch.cat(feature_batches), features)
assert torch.equal(torch.cat(label_batches), labels)

first_x, first_y = next(iter(loader))
row, target = dataset[0]
assert torch.equal(first_x[0], row)
assert first_y[0].item() == target.item()
