import torch
from torch.utils.data import DataLoader, Dataset

pixels = torch.tensor(
    [[0, 64, 255], [128, 32, 192]], dtype=torch.uint8
)
print(pixels.shape)     # torch.Size([2, 3])

def prepare_image(image):
    scaled = image.to(torch.float32) / 255.0
    return scaled.unsqueeze(0)

def prepare_label(label):
    return torch.tensor(label, dtype=torch.long)

sample = prepare_image(pixels)
assert sample.shape == (1, 2, 3)
assert sample.dtype == torch.float32

class GrayImageDataset(Dataset):
    def __init__(self, images, labels, transform=None, target_transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label

images = torch.tensor([
    [[0, 64, 255], [128, 32, 192]],
    [[255, 0, 64], [0, 128, 32]],
    [[32, 128, 0], [255, 192, 64]],
], dtype=torch.uint8)

dataset = GrayImageDataset(
    images, [2, 1, 0],
    transform=prepare_image, target_transform=prepare_label,
)
batch_x, batch_y = next(iter(DataLoader(dataset, batch_size=2)))
print(batch_x.shape, batch_y)   # torch.Size([2, 1, 2, 3]), tensor([2, 1])
