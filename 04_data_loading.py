"""Group five labeled samples into batches with Dataset and DataLoader."""

import torch
from torch.utils.data import DataLoader, Dataset


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        # TODO 1: Return the number of samples.
        return len(self.features) # or self.features.shape[0]

    def __getitem__(self, index):
        # TODO 2: Return the feature row and label at the same index.
        return self.features[index], self.labels[index]


features = torch.arange(1, 16, dtype=torch.float32).reshape(5, 3)
labels = torch.tensor([3, 2, 0, 1, 3], dtype=torch.long)
dataset = FeatureDataset(features, labels)
batch_size = 2

# TODO 3: Build a DataLoader using dataset and batch_size. Keep shuffle disabled.
loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

if loader is None:
    print("Fill the three TODOs, then run the file again.")
else:
    assert len(dataset) == 5
    sample, label = dataset[1]
    print("Sample 1:", sample, "Label:", label)
    torch.testing.assert_close(sample, torch.tensor([4., 5., 6.]))
    torch.testing.assert_close(label, torch.tensor(2))

    feature_batches = []
    label_batches = []
    for step, (batch_x, batch_y) in enumerate(loader, start=1):
        print(f"Batch {step}: x={list(batch_x.shape)}, y={list(batch_y.shape)}, labels={batch_y.tolist()}")
        feature_batches.append(batch_x)
        label_batches.append(batch_y)

    sizes = [len(batch) for batch in feature_batches]
    assert sizes == [len(part) for part in features.split(batch_size)]
    torch.testing.assert_close(torch.cat(feature_batches), features)
    torch.testing.assert_close(torch.cat(label_batches), labels)
    print("Data loading checks passed.")
